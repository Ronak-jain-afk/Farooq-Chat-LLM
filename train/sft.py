#!/usr/bin/env python3
import os
import math
import re
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.config import GPTConfig, param_count
from model.architecture import GPT
from tokenizer.train_tokenizer import Tokenizer


def build_sft_data(chat_path, tokenizer, output_path):
    with open(chat_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    pairs = []
    for i in range(0, len(lines) - 1, 2):
        if i + 1 < len(lines):
            user_msg = lines[i]
            assistant_msg = lines[i + 1]
            formatted = f"[USER] {user_msg} [SEP] [ASSISTANT] {assistant_msg} "
            pairs.append(formatted)

    example_list = []
    for pair in pairs:
        tokens = tokenizer.encode(pair)
        example_list.append(np.array(tokens, dtype=np.int64))

    max_len = max(len(t) for t in example_list)
    padded = np.full((len(example_list), max_len), tokenizer.pad_id, dtype=np.int64)
    for i, tokens in enumerate(example_list):
        padded[i, :len(tokens)] = tokens

    np.save(output_path, padded)
    lengths_path = str(output_path).replace('.npy', '_lengths.npy')
    np.save(lengths_path, np.array([len(t) for t in example_list], dtype=np.int32))

    print(f"SFT: Created {len(example_list)} examples, max_len={max_len}")
    return len(example_list)


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, npy_path, tokenizer, seq_len):
        self.data = np.load(npy_path)
        self.lengths = np.load(str(npy_path).replace('.npy', '_lengths.npy'))
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokens = self.data[idx].copy()
        actual_len = int(self.lengths[idx])

        if actual_len > self.seq_len + 1:
            tokens = tokens[:self.seq_len + 1]
            actual_len = self.seq_len + 1

        if actual_len < self.seq_len + 1:
            padded = np.full(self.seq_len + 1, self.tokenizer.pad_id, dtype=np.int64)
            padded[:actual_len] = tokens[:actual_len]
            tokens = padded

        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)

        sep_id = self.tokenizer.sp.piece_to_id("[SEP]")
        if sep_id == self.tokenizer.sp.unk_id():
            sep_id = 6

        sep_positions = (y == sep_id).nonzero(as_tuple=True)[0]
        if len(sep_positions) > 0:
            y[:sep_positions[-1] + 1] = -100

        if actual_len < self.seq_len + 1:
            y[actual_len - 1:] = -100

        return x, y


def get_lr(step, max_steps, warmup=50, base_lr=1e-4, min_lr=1e-5):
    if step < warmup:
        return base_lr * step / warmup
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup) / (max_steps - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (base_lr - min_lr)


def find_best_checkpoint(checkpoint_dir):
    ckpt_dir = Path(checkpoint_dir)
    ckpt_files = list(ckpt_dir.glob("ckpt_step_*.pt"))
    if not ckpt_files:
        return None

    def step_num(path):
        m = re.search(r'ckpt_step_(\d+)\.pt', path.name)
        return int(m.group(1)) if m else 0

    ckpt_files.sort(key=step_num)
    return str(ckpt_files[-1])


def main(args):
    base_dir = Path(__file__).parent.parent

    config = GPTConfig()
    config.checkpoint_dir = str(base_dir / "checkpoints")

    print("=" * 50)
    print("SFT - SUPERVISED FINE-TUNING")
    print("=" * 50)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("\nBuilding SFT data...")
    tokenizer = Tokenizer(str(base_dir / "tokenizer" / "spm.model"))
    sft_train_path = base_dir / "data" / "sft_train.npy"
    build_sft_data(base_dir / "data" / "chat_clean.txt", tokenizer, sft_train_path)

    print("\nLoading model...")
    model = GPT(config)
    print(f"Parameters: {param_count(model)}")

    checkpoint_path = args.resume
    if not checkpoint_path:
        checkpoint_path = find_best_checkpoint(config.checkpoint_dir)

    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("No checkpoint found, using randomly initialized model")

    model = model.to(device)
    model.train()

    train_ds = SFTDataset(sft_train_path, tokenizer, config.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    train_iter = iter(train_loader)

    print(f"Training batches: {len(train_loader)}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.sft_lr,
        betas=(0.9, 0.95),
        weight_decay=0.01
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))

    print("\n" + "=" * 50)
    print("TRAINING SFT")
    print("=" * 50)

    for step in range(config.sft_max_steps):
        lr = get_lr(step, config.sft_max_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        optimizer.zero_grad()
        total_loss = 0.0

        for micro_step in range(config.sft_grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)

            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, loss = model(x, y)

            loss = loss / config.sft_grad_accum
            scaler.scale(loss).backward()
            total_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 50 == 0:
            print(f"step {step:5d} | loss {total_loss:.4f} | lr {lr:.2e}")

    output_path = base_dir / "checkpoints" / "sft_final.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
    }, output_path)
    print(f"\nSFT complete! Saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    main(args)
