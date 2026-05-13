#!/usr/bin/env python3
import os
import json
import re
import argparse
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.config import GPTConfig, param_count
from model.architecture import GPT
from tokenizer.train_tokenizer import Tokenizer


def find_best_checkpoint(checkpoint_dir):
    ckpt_dir = Path(checkpoint_dir)
    sft_path = ckpt_dir / "sft_final.pt"
    if sft_path.exists():
        return str(sft_path)
    ckpt_files = list(ckpt_dir.glob("ckpt_step_*.pt"))
    if not ckpt_files:
        return None

    def step_num(path):
        m = re.search(r'ckpt_step_(\d+)\.pt', path.name)
        return int(m.group(1)) if m else 0

    ckpt_files.sort(key=step_num)
    return str(ckpt_files[-1])


def generate_json(model, tokenizer, prompt: str, schema_hint: str = "", max_tokens: int = 200):
    system_hint = (
        f"Respond ONLY with valid JSON. {schema_hint}\n"
        "[USER] " + prompt + " [SEP] [ASSISTANT] {"
    )
    device = next(model.parameters()).device

    for attempt in range(3):
        tokens = tokenizer.encode(system_hint)
        generated = model.generate(
            torch.tensor([tokens]).to(device),
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_k=50
        )
        text = "{" + tokenizer.decode(generated[0][len(tokens):].tolist())
        try:
            depth, start, end = 0, 0, 0
            for i, ch in enumerate(text):
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            return json.loads(text[:end])
        except (json.JSONDecodeError, ValueError):
            continue
    return {"response": text.strip()}


def chat_loop(model, tokenizer, config, args):
    device = next(model.parameters()).device
    print("TinyGPT ready. Type your message (or 'quit' to exit, 'reset' to clear history)\n")
    history = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.lower() == "reset":
            history = []
            print("  [History cleared]\n")
            continue
        if not user_input:
            continue

        context = ""
        for u, a in history[-3:]:
            context += f"[USER] {u} [SEP] [ASSISTANT] {a}\n"
        context += f"[USER] {user_input} [SEP] [ASSISTANT]"

        if args.json_mode:
            response = generate_json(model, tokenizer, user_input, max_tokens=args.max_tokens)
            response_text = json.dumps(response, indent=2)
        else:
            token_ids = tokenizer.encode(context)
            max_ctx = config.max_seq_len - args.max_tokens
            if len(token_ids) > max_ctx:
                token_ids = token_ids[-max_ctx:]

            with torch.no_grad():
                out = model.generate(
                    torch.tensor([token_ids]).to(device),
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k
                )

            new_tokens = out[0][len(token_ids):].tolist()
            eos = tokenizer.eos_id
            if eos in new_tokens:
                new_tokens = new_tokens[:new_tokens.index(eos)]

            response_text = tokenizer.decode(new_tokens).strip()

        print(f"Bot: {response_text}\n")
        history.append((user_input, response_text))


def main(args):
    base_dir = Path(__file__).parent.parent

    config = GPTConfig()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("Loading tokenizer...")
    tokenizer = Tokenizer(str(base_dir / "tokenizer" / "spm.model"))

    print("Loading model...")
    model = GPT(config)

    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        checkpoint_path = find_best_checkpoint(base_dir / "checkpoints")

    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
        step = checkpoint.get('step', 'N/A')
        val_loss = checkpoint.get('val_loss', 'N/A')
        print(f"Loaded checkpoint: {checkpoint_path}")
        print(f"Step: {step}, Val loss: {val_loss}")
    else:
        print("No checkpoint found, using randomly initialized model")

    model = model.to(device)
    model.eval()

    print(f"Model parameters: {param_count(model)}")
    print(f"Device: {device}")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}, Max tokens: {args.max_tokens}")
    if args.json_mode:
        print("JSON mode: enabled")

    print("-" * 50)
    chat_loop(model, tokenizer, config, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyGPT local inference")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--max_tokens", type=int, default=150)
    parser.add_argument("--json_mode", action="store_true")
    args = parser.parse_args()
    main(args)
