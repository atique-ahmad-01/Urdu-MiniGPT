"""Generate Urdu text. Put [MASK:n] in the text where n tokens are missing.

python diffusion/generate.py --length 40
python diffusion/generate.py --text "پاکستان [MASK:12] میچ جیت لیا۔" --strategy remask --trace
"""
import argparse
import re

import torch

from diffusion_model import load_model, pick_device
from mask_tokenizer import MASK_ID, load_tokenizer
from sampler import STRATEGIES, denoise


def encode_with_masks(sp, text):
    """Turn 'text [MASK:n] text' into token IDs with n mask tokens."""
    ids = []
    for part in re.split(r"(\[MASK:\d+\])", text):
        if part.startswith("[MASK:"):
            ids += [MASK_ID] * int(part[6:-1])
        elif part.strip():
            ids += sp.encode(part.strip())
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="", help="text with [MASK:n] gaps; empty = write from nothing")
    parser.add_argument("--length", type=int, default=64, help="number of tokens when --text is empty")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--strategy", default="confidence", choices=STRATEGIES)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", action="store_true", help="print every step")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    sp = load_tokenizer()
    model = load_model("checkpoints/diffusion/best.pt", device)
    ids = encode_with_masks(sp, args.text) if args.text else [MASK_ID] * args.length
    if len(ids) > model.cfg.block_size or MASK_ID not in ids:
        parser.error(f"need at least one [MASK:n] and at most {model.cfg.block_size} tokens (got {len(ids)})")

    x = torch.tensor([ids], device=device)
    out, trace = denoise(model, x, args.steps, args.strategy, args.temperature)
    if args.trace:
        for s in trace:
            print(f"step {s['step']:2d} | t {s['t']:3d} | masks left {s['masks_left']:3d} | {sp.decode(s['ids'])}")
    print(sp.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
