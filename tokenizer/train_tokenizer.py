#!/usr/bin/env python3
import os
import numpy as np
import sentencepiece as spm
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


def split_data(chat_clean_path, train_path, val_path, val_ratio=0.1):
    """Split chat_clean.txt into train/val by line."""
    with open(chat_clean_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    split_idx = int(len(lines) * (1 - val_ratio))
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]

    with open(train_path, 'w', encoding='utf-8') as f:
        f.writelines(train_lines)

    with open(val_path, 'w', encoding='utf-8') as f:
        f.writelines(val_lines)

    print(f"Split data: {len(train_lines)} train, {len(val_lines)} val lines")


def train_tokenizer(train_path, model_prefix):
    """Train SentencePiece BPE tokenizer."""
    spm.SentencePieceTrainer.train(
        input=train_path,
        model_prefix=model_prefix,
        vocab_size=8000,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols=["[USER]", "[ASSISTANT]", "[SEP]"],
        input_sentence_size=500000,
        shuffle_input_sentence=True,
    )
    print(f"Tokenizer trained: {model_prefix}.model")


class Tokenizer:
    """SentencePiece tokenizer wrapper."""

    def __init__(self, model_path="tokenizer/spm.model"):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self._vocab_size = self.sp.get_piece_size()

    def encode(self, text: str) -> list[int]:
        ids = self.sp.encode(text)
        return [self.bos_id] + ids

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bos_id(self) -> int:
        return self.sp.bos_id()

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    @property
    def pad_id(self) -> int:
        return self.sp.pad_id()


class TextDataset(Dataset):
    """Text dataset with optional random crop augmentation."""

    def __init__(self, filepath, tokenizer, seq_len, augment=True):
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()

        self.token_ids = np.array(tokenizer.encode(text), dtype=np.int64)
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.augment = augment

        self.num_windows = max(0, (len(self.token_ids) - 1) // seq_len)

    def __len__(self):
        return self.num_windows

    def __getitem__(self, idx):
        if self.augment:
            max_start = len(self.token_ids) - self.seq_len - 1
            start = np.random.randint(0, max(max_start + 1, 1))
        else:
            start = idx * self.seq_len

        x = self.token_ids[start:start + self.seq_len]
        y = self.token_ids[start + 1:start + self.seq_len + 1]

        return x, y


def main():
    base_dir = Path(__file__).parent.parent

    chat_clean = base_dir / "data" / "chat_clean.txt"
    train_txt = base_dir / "data" / "train.txt"
    val_txt = base_dir / "data" / "val.txt"
    spm_prefix = base_dir / "tokenizer" / "spm"

    print("=" * 50)
    print("STEP 1: Splitting data (90% train / 10% val)")
    print("=" * 50)
    split_data(chat_clean, train_txt, val_txt)

    print("\n" + "=" * 50)
    print("STEP 2: Training SentencePiece BPE tokenizer")
    print("=" * 50)
    train_tokenizer(train_txt, str(spm_prefix))

    print("\n" + "=" * 50)
    print("STEP 3: Verifying tokenizer")
    print("=" * 50)
    tokenizer = Tokenizer(str(spm_prefix) + ".model")

    test_text = "Hello, how are you?"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    print(f"Vocab size:      {tokenizer.vocab_size}")
    print(f"BOS id:         {tokenizer.bos_id}")
    print(f"EOS id:         {tokenizer.eos_id}")
    print(f"PAD id:         {tokenizer.pad_id}")
    print(f"Test encode:    {test_text}")
    print(f"Encoded:        {encoded}")
    print(f"Decoded:        {decoded}")

    print("\n" + "=" * 50)
    print("STEP 4: Computing dataset statistics")
    print("=" * 50)

    train_chars = len(open(train_txt).read())
    val_chars = len(open(val_txt).read())

    train_tokens = len(tokenizer.encode(open(train_txt).read()))
    val_tokens = len(tokenizer.encode(open(val_txt).read()))

    print(f"Train tokens:   {train_tokens:,}")
    print(f"Val tokens:     {val_tokens:,}")
    print(f"Total tokens:   {train_tokens + val_tokens:,}")
    print(f"Compression:    {train_chars / train_tokens:.2f} chars/token")

    print("\n" + "=" * 50)
    print("STEP 5: Testing TextDataset")
    print("=" * 50)

    train_ds = TextDataset(train_txt, tokenizer, seq_len=256, augment=True)
    val_ds = TextDataset(val_txt, tokenizer, seq_len=256, augment=False)

    x, y = train_ds[0]
    print(f"Dataset lengths: train={len(train_ds)}, val={len(val_ds)}")
    print(f"Sample x shape:  {x.shape}, dtype: {x.dtype}")
    print(f"Sample y shape:  {y.shape}, dtype: {y.dtype}")

    print("\n" + "=" * 50)
    print("TOKENIZER TRAINING COMPLETE")
    print("=" * 50)
    print(f"Outputs:")
    print(f"  - tokenizer/spm.model")
    print(f"  - tokenizer/spm.vocab")
    print(f"  - data/train.txt")
    print(f"  - data/val.txt")


if __name__ == "__main__":
    main()