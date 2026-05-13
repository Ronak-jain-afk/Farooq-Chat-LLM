#!/usr/bin/env python3
import os
import math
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
from tokenizer.train_tokenizer import Tokenizer, TextDataset


def get_param_groups(model, config):
    decay = []
    no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bias' in name or 'ln' in name or 'layer_norm' in name:
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {'params': decay, 'weight_decay': config.weight_decay},
        {'params': no_decay, 'weight_decay': 0.0}
    ]


def get_lr(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if step > config.max_steps:
        return config.min_lr
    decay_ratio = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def evaluate(model, val_loader, config, device):
    model.eval()
    losses = []
    val_iter = iter(val_loader)
    for _ in range(config.eval_iters):
        try:
            x, y = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            x, y = next(val_iter)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(model, optimizer, step, val_loss, config):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    path = os.path.join(config.checkpoint_dir, f"ckpt_step_{step}.pt")
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
    }, path)
    print(f"  >> Checkpoint saved: {path}")


def load_checkpoint(path, model, optimizer, config):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    step = checkpoint['step']
    val_loss = checkpoint.get('val_loss', 0.0)
    print(f"Resumed from step {step}, val_loss {val_loss:.4f}")
    return step, val_loss


def main(args):
    base_dir = Path(__file__).parent.parent

    config = GPTConfig()
    config.checkpoint_dir = str(base_dir / "checkpoints")

    print("=" * 50)
    print("INITIALIZING MODEL")
    print("=" * 50)
    model = GPT(config)
    print(f"Model parameters: {param_count(model)}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    model = model.to(device)

    print("\n" + "=" * 50)
    print("LOADING DATA")
    print("=" * 50)
    tokenizer = Tokenizer(str(base_dir / "tokenizer" / "spm.model"))

    train_ds = TextDataset(
        base_dir / "data" / "train.txt",
        tokenizer,
        seq_len=config.max_seq_len,
        augment=True
    )
    val_ds = TextDataset(
        base_dir / "data" / "val.txt",
        tokenizer,
        seq_len=config.max_seq_len,
        augment=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    print("\n" + "=" * 50)
    print("INITIALIZING OPTIMIZER")
    print("=" * 50)
    param_groups = get_param_groups(model, config)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.learning_rate,
        betas=(0.9, 0.95)
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))

    start_step = 0
    if args.resume:
        start_step, _ = load_checkpoint(args.resume, model, optimizer, config)

    print("\n" + "=" * 50)
    print("TRAINING")
    print("=" * 50)

    train_iter = iter(train_loader)
    val_iter = iter(val_loader)

    for step in range(start_step, config.max_steps):

        lr = get_lr(step, config)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        model.train()
        optimizer.zero_grad()
        total_loss = 0.0

        for micro_step in range(config.grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(device)
            y = y.to(device)

            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, loss = model(x, y)

            loss = loss / config.grad_accum_steps
            scaler.scale(loss).backward()
            total_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step % 50 == 0:
            print(f"step {step:5d} | loss {total_loss:.4f} | lr {lr:.2e}")

        if step % config.eval_interval == 0 and step > 0:
            val_loss = evaluate(model, val_loader, config, device)
            print(f"  >> val loss: {val_loss:.4f}")

        if step % config.checkpoint_interval == 0 and step > 0:
            save_checkpoint(model, optimizer, step, val_loss, config)

    val_loss = evaluate(model, val_loader, config, device)
    print(f"\n  >> final val loss: {val_loss:.4f}")
    save_checkpoint(model, optimizer, config.max_steps, val_loss, config)

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    main(args)