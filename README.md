# TinyGPT — Local Chat Language Model
**This backfired on me cause i had a really small chat(~9k tokens only), ik thats way too small for a LLM, so in a way i failed, not because the code doesn't work, but cause i haven't got enough required data... if anyone has a large(500k-1M tokens) Chat, feel free to use this model to train on your chat**

A 5–20M parameter GPT trained on your own WhatsApp conversations.
Runs on a single RTX 4050 (6 GB VRAM). No cloud. No HuggingFace.

## Quick Start

### 1. Install dependencies
```bash
pip install torch>=2.2.0 sentencepiece>=0.1.99 numpy>=1.24
```
Or use CUDA version for GPU:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. Add your WhatsApp export
Export your chat from WhatsApp (Settings → Chat → Export Chat → Without Media).
Place the resulting .txt file at:
    data/chat.txt

### 3. Clean the chat
```bash
python data/clean_chat.py --input data/chat.txt --output data/chat_clean.txt
```
Inspect `data/chat_clean_preview.txt` to verify the output looks correct.

### 4. Train the tokenizer
```bash
python tokenizer/train_tokenizer.py
```
Outputs: tokenizer/spm.model, data/train.txt, data/val.txt

### 5. Pretrain the model
```bash
python train/pretrain.py
```
Checkpoints saved to checkpoints/ every 500 steps.
Expect ~2–4 hours on RTX 4050 for 5000 steps with the SMALL config.

### 6. Fine-tune (SFT)
```bash
python train/sft.py
```
Takes ~10–20 minutes.
Saves checkpoints/sft_final.pt

### 7. Chat
```bash
python inference/chat.py
```
Optional flags:
    --temperature 0.9      (more creative)
    --top_k 40             (tighter sampling)
    --max_tokens 200       (longer responses)
    --json_mode            (structured output)

## Configuration

All hyperparameters are in `model/config.py`.
Key knobs for your dataset size:

| Dataset size | Recommended config |
|---|---|
| < 50k tokens | SMALL (n_layer=6, n_embd=384), dropout=0.15 |
| 50k–200k tokens | SMALL or MEDIUM, dropout=0.1 |
| > 200k tokens | MEDIUM (n_layer=8, n_embd=512) |

## Overfitting Mitigation

This project uses four complementary techniques for small datasets:
1. **Dropout** (0.1) on attention weights and residual paths
2. **Label smoothing** (0.1) in the cross-entropy loss
3. **Random crop augmentation** in TextDataset (each epoch sees different windows)
4. **Weight decay** (0.1) via AdamW

If val_loss diverges from train_loss early: increase dropout to 0.15 and reduce max_steps.

## Architecture Summary

- Causal decoder-only Transformer (GPT-2 style)
- Pre-norm (LayerNorm before attention and MLP)
- Learned positional embeddings
- Weight-tied input/output embeddings
- GELU activations
- bfloat16 mixed precision + gradient accumulation

## Expected Training Loss

| Step | Approximate loss |
|---|---|
| 0 | ~ln(8000) ≈ 8.99 |
| 500 | ~4.5–5.5 |
| 2000 | ~3.0–4.0 |
| 5000 | ~2.5–3.5 |

Values vary significantly depending on dataset size and content diversity.

## Overfitting Cheat Sheet

| Symptom | Fix |
|---|---|
| Val loss rises after step ~500 | Increase `dropout` to 0.15, reduce `max_steps` |
| Model generates only gibberish | Check tokenizer — run the encode/decode sanity print |
| OOM on GPU | Halve `batch_size`, double `grad_accum_steps` |
| Training very slow | Set `compile_model=True` (requires PyTorch >= 2.1) |
| Model repeats the same phrase | Lower `temperature` to 0.7, reduce `top_k` to 30 |
| Generations cut off mid-sentence | Increase `max_tokens` in inference CLI |

## Parameter Count Reference

| Config | n_layer | n_embd | n_head | Params | VRAM (bf16) |
|---|---|---|---|---|---|
| Tiny | 4 | 256 | 4 | ~2M | ~0.5 GB |
| Small | 6 | 384 | 6 | ~5M | ~1.0 GB |
| Medium | 8 | 512 | 8 | ~15M | ~2.5 GB |
| Large | 10 | 640 | 10 | ~30M | ~5.0 GB |

The RTX 4050 has 6 GB VRAM. At batch_size=32, seq_len=256, the Medium config uses ~3.5 GB
total (model + activations + optimizer states). Large fits at batch_size=16.