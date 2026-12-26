"""Fixed-length windows from the encoded files of Assignment 3 (src/encode_data.py)."""
import numpy as np
import torch

from mask_tokenizer import PAD_ID, PROTECTED

SHORT_PROB = 0.3  # share of training windows that are cut short and padded
MIN_LEN = 16


def load_split(split):
    return torch.from_numpy(np.load(f"data/encoded/{split}.npy").astype(np.int64))


def random_batch(data, batch_size, block_size):
    """Random windows. Some are shorter, so the model also learns to work with short texts."""
    starts = torch.randint(len(data) - block_size + 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    for row in x:
        if torch.rand(1).item() < SHORT_PROB:
            length = torch.randint(MIN_LEN, block_size, (1,)).item()
            row[length:] = PAD_ID
    return x


def all_windows(data, block_size):
    """Every token once: non-overlapping windows, the last one is padded."""
    n = -(-len(data) // block_size)
    x = torch.full((n * block_size,), PAD_ID)
    x[:len(data)] = data
    return x.view(n, block_size)


def clean_windows(data, length, count):
    """Evenly spread windows that lie inside one document (no special tokens inside)."""
    good = []
    for i in range(0, len(data) - length, length):
        w = data[i:i + length]
        if not torch.isin(w, torch.tensor(PROTECTED)).any():
            good.append(w)
    picks = torch.linspace(0, len(good) - 1, min(count, len(good))).long().tolist()
    return torch.stack([good[i] for i in picks])
