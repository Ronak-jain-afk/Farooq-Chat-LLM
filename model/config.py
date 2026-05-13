from dataclasses import dataclass, field
import torch


@dataclass
class GPTConfig:

    vocab_size: int = 8000
    max_seq_len: int = 256

    # --- TINY preset (~2.4M params, good for <50k tokens) ---
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    mlp_ratio: float = 4.0
    dropout: float = 0.2

    # --- SMALL preset (~5M params) ---
    # n_layer: int = 6
    # n_head: int = 6
    # n_embd: int = 384
    # mlp_ratio: float = 4.0
    # dropout: float = 0.15

    # --- Training ---
    batch_size: int = 32
    grad_accum_steps: int = 4
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 50
    max_steps: int = 500
    eval_interval: int = 50
    eval_iters: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    label_smoothing: float = 0.1

    # --- System ---
    device: str = "cuda"
    dtype: str = "bfloat16"
    compile_model: bool = False

    # --- Checkpointing ---
    checkpoint_dir: str = "checkpoints/"
    checkpoint_interval: int = 100

    # --- SFT ---
    sft_lr: float = 1e-4
    sft_max_steps: int = 500
    sft_grad_accum: int = 2


def param_count(model) -> str:
    """Returns total trainable parameter count as a human-readable string."""
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    return f"{n/1_000:.1f}K"