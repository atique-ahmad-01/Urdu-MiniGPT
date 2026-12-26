"""Part 5.3 and part 6: one full trace per strategy, then the five generation challenges."""
import json
from pathlib import Path

import torch

from data import clean_windows, load_split
from diffusion_model import load_model, pick_device
from generate import encode_with_masks
from mask_tokenizer import MASK_ID, UNK_ID, load_tokenizer
from sampler import STRATEGIES, denoise

OUT = Path("results/diffusion")
STEPS = 16

# Specified words at fixed places, [MASK:n] is a gap of n tokens
CONSTRAINED = [
    "پاکستان [MASK:8] میچ [MASK:8] کامیابی [MASK:4] ۔",
    "[MASK:6] وزیر اعظم [MASK:8] عوام [MASK:8] ہے۔",
    "لاہور [MASK:10] پولیس نے [MASK:10] گرفتار کر لیا۔",
]

# The course corpus is news and has no verses, so we use classical couplets (Ghalib, Ghalib, Mir, Iqbal).
# main() checks that none of these lines is in the training text.
POEMS = [
    ("ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے", "بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"),
    ("دل ناداں تجھے ہوا کیا ہے", "آخر اس درد کی دوا کیا ہے"),
    ("پتا پتا بوٹا بوٹا حال ہمارا جانے ہے", "جانے نہ جانے گل ہی نہ جانے باغ تو سارا جانے ہے"),
    ("ستاروں سے آگے جہاں اور بھی ہیں", "ابھی عشق کے امتحاں اور بھی ہیں"),
]

device = pick_device()
sp = load_tokenizer()
model = load_model("checkpoints/diffusion/best.pt", device)


def text(ids):
    """Decode, writing every run of masks as [MASK:n]."""
    out, run, part = [], 0, []
    for i in list(ids) + [None]:
        if i == MASK_ID:
            run += 1
            continue
        if run:
            out += [sp.decode(part), f"[MASK:{run}]"]
            run, part = 0, []
        if i is not None:
            part.append(i)
    return " ".join(p for p in out + [sp.decode(part)] if p)


def solve(x, reference=None, seed=42):
    """Fill the masks of one sequence and describe the result."""
    torch.manual_seed(seed)
    x = x.to(device)
    out, _ = denoise(model, x.unsqueeze(0), STEPS, "confidence")
    out, gap = out[0], x == MASK_ID
    assert torch.equal(out[~gap], x[~gap])  # the given tokens must survive
    lines = [f"- Input: {text(x.tolist())}", f"- Output: {sp.decode(out.tolist())}"]
    result = {"input": text(x.tolist()), "output": sp.decode(out.tolist()), "generated": sp.decode(out[gap].tolist()),
              "masked": gap.sum().item(), "given": (~gap).sum().item()}
    if reference is not None:
        right = (out[gap] == reference.to(device)[gap]).sum().item()
        result.update(original=sp.decode(reference.tolist()), correct=right)
        lines += [f"- Original: {result['original']}", f"- Tokens recovered: {right} of {result['masked']}"]
    return result, lines


def hide(window, start, end):
    x = window.clone()
    x[start:end] = MASK_ID
    return x


def save_traces():
    """Same start and seed for each strategy; the start is fully masked."""
    denoise(model, torch.full((1, 32), MASK_ID, device=device), 8)  # warm-up, so step 1 is not timed with GPU start-up
    traces, lines = {}, ["# Generation traces", "", "32 tokens from an entirely masked sequence, 8 steps, seed 42.", ""]
    for strategy in STRATEGIES:
        torch.manual_seed(42)
        x = torch.full((1, 32), MASK_ID, device=device)
        _, trace = denoise(model, x, 8, strategy)
        traces[strategy] = trace
        lines += [f"## {strategy}", "", "| Step | t | Masks left | Mean confidence | Revised | Time (ms) | Text |",
                  "|---:|---:|---:|---:|---:|---:|---|"]
        before = x[0].tolist()
        for s in trace:
            shown = [c for i, c in zip(s["ids"], s["confidence"]) if i != MASK_ID]
            s["revised"] = sum(a != MASK_ID and a != b for a, b in zip(before, s["ids"]))
            before = s["ids"]
            s["text"] = text(s["ids"])
            lines.append(f"| {s['step']} | {s['t']} | {s['masks_left']} | {sum(shown) / len(shown):.3f} | "
                         f"{s['revised']} | {1000 * s['seconds']:.0f} | {s['text']} |")
        lines.append("")
    (OUT / "traces.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    (OUT / "traces.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    save_traces()
    windows = clean_windows(load_split("val"), 48, 3)
    tasks = {
        "Unconditional generation": [(torch.full((n,), MASK_ID), None) for n in (32, 48, 64)],
        "Text infilling": [(hide(w, 16, 32), w) for w in windows],
        "Backward completion": [(hide(w, 0, 24), w) for w in windows],
        "Constrained generation": [(torch.tensor(encode_with_masks(sp, s)), None) for s in CONSTRAINED],
        "Poetry restoration": [],
    }
    train_text = Path("data/clean/train.txt").read_text(encoding="utf-8")
    for a, b in POEMS:
        assert a not in train_text and b not in train_text
        first, second = sp.encode(a), sp.encode(b)
        verse = torch.tensor(first + second)
        assert UNK_ID not in verse
        # hide two whole words in the middle of the second line (all of their tokens)
        words = [len(first) + i for i, p in enumerate(sp.id_to_piece(second)) if p.startswith("▁")]
        middle = len(words) // 2 - 1
        end = words[middle + 2] if middle + 2 < len(words) else len(verse)
        tasks["Poetry restoration"].append((hide(verse, words[middle], end), verse))

    results, lines = {}, ["# Generation challenges", "", f"Confidence-based unmasking, {STEPS} steps, temperature 0.8.", ""]
    for name, examples in tasks.items():
        lines += [f"## {name}", ""]
        results[name] = []
        for i, (x, ref) in enumerate(examples, 1):
            result, desc = solve(x, ref, seed=41 + i)
            results[name].append(result)
            lines += [f"**Example {i}**", "", *desc, ""]
    (OUT / "challenges.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "challenges.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
