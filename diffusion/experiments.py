"""Part 7.1-7.4: controlled experiments on the validation set. One thing changes at a time."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from corruption import corrupt, timestep_for
from data import all_windows, clean_windows, load_split
from diffusion_model import load_model, pick_device
from mask_tokenizer import MASK_ID, load_tokenizer
from metrics import bleu, distinct, rouge_l
from minigpt import gpt_loss, load_minigpt
from sampler import STRATEGIES, denoise

OUT = Path("results/diffusion")
LEVELS = [0.25, 0.5, 0.75, 1.0]
SEEDS = [1, 2, 3]

device = pick_device()
sp = load_tokenizer()
val = load_split("val")
model = load_model("checkpoints/diffusion/best.pt", device)
gpt = load_minigpt(device)


@torch.no_grad()
def reconstruction(net, schedule):
    """One forward pass at each masking level. The masks are the same for every model."""
    rows = []
    x0 = all_windows(val, 128)
    for level in LEVELS:
        gen = torch.Generator().manual_seed(1234)
        xt, _, mask = corrupt(x0, torch.full((len(x0),), level), gen)
        t = timestep_for(level, schedule)
        loss, top1, top5 = 0.0, 0, 0
        for a, b, m in zip(xt.split(64), x0.split(64), mask.split(64)):
            logits = net(a.to(device), torch.full((len(a),), t, device=device)).cpu()[m]
            best = logits.topk(5, dim=-1).indices
            loss += torch.nn.functional.cross_entropy(logits, b[m], reduction="sum").item()
            top1 += (best[:, 0] == b[m]).sum().item()
            top5 += (best == b[m][:, None]).any(-1).sum().item()
        n = mask.sum().item()
        rows.append({"level": level, "t": t, "loss": loss / n, "top1": 100 * top1 / n, "top5": 100 * top5 / n})
    return rows


def generation(steps, strategy):
    """Infill the middle 48 of 96 tokens, and write 64 tokens from nothing. Mean over three seeds."""
    windows = clean_windows(val, 96, 100).to(device)
    x = windows.clone()
    x[:, 24:72] = MASK_ID
    refs = [sp.decode(w) for w in windows[:, 24:72].tolist()]
    denoise(model, x[:1], steps, strategy)  # warm-up, not timed
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        start = time.time()
        out, _ = denoise(model, x, steps, strategy)
        seconds = time.time() - start
        texts = [sp.decode(o) for o in out[:, 24:72].tolist()]
        free, _ = denoise(model, torch.full((100, 64), MASK_ID, device=device), steps, strategy)
        free_texts = [sp.decode(o) for o in free.tolist()]
        rows.append({
            "accuracy": 100 * (out == windows)[:, 24:72].float().mean().item(),
            "bleu": bleu(texts, refs), "rouge_l": rouge_l(texts, refs),
            "free_distinct1": distinct(free_texts, 1), "free_distinct2": distinct(free_texts, 2),
            "free_gpt_loss": gpt_loss(gpt, free), "seconds": seconds,
        })
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def generation_table(name, results):
    lines = [f"| {name} | Token acc % | BLEU | ROUGE-L | Distinct-1 | Distinct-2 | MiniGPT loss | Seconds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, r in results.items():
        lines.append(f"| {key} | {r['accuracy']:.2f} | {r['bleu']:.2f} | {r['rouge_l']:.2f} | {r['free_distinct1']:.1f} | "
                     f"{r['free_distinct2']:.1f} | {r['free_gpt_loss']:.2f} | {r['seconds']:.2f} |")
    return lines


def plot_training():
    log = json.loads((OUT / "training_best.json").read_text())
    steps = [h["step"] for h in log["history"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    for split in ["train", "val"]:
        a.plot(steps, [h[f"{split}_loss"] for h in log["history"]], label=split)
        b.plot(steps, [100 * h[f"{split}_acc"] for h in log["history"]], label=split)
    a.axvline(log["best"]["step"], color="gray", ls="--", lw=1, label="best checkpoint")
    a.set_ylabel("masked-token loss")
    b.set_ylabel("masked-token accuracy (%)")
    for ax in (a, b):
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss_curve.png", dpi=200)


def main():
    plot_training()
    lines = ["# Controlled experiments (validation set)", ""]
    results = {}

    lines += ["## 7.1 Linear vs cosine (matched short runs, same evaluation masks)", "",
              "| Schedule | Masked | t | Loss | Top-1 % | Top-5 % |", "|---|---:|---:|---:|---:|---:|"]
    results["schedule"] = {}
    for schedule in ["linear", "cosine"]:
        rows = reconstruction(load_model(f"checkpoints/diffusion/pilot_{schedule}.pt", device), schedule)
        results["schedule"][schedule] = rows
        for r in rows:
            lines.append(f"| {schedule} | {r['level']:.0%} | {r['t']} | {r['loss']:.3f} | {r['top1']:.2f} | {r['top5']:.2f} |")

    results["steps"] = {n: generation(n, "confidence") for n in [4, 8, 16, 32]}
    lines += ["", "## 7.2 Number of reverse steps (confidence-based)", "", *generation_table("Steps", results["steps"])]

    results["corruption"] = reconstruction(model, "linear")
    lines += ["", "## 7.3 Corruption level (one forward pass)", "", "| Masked | Loss | Top-1 % | Top-5 % |", "|---:|---:|---:|---:|"]
    for r in results["corruption"]:
        lines.append(f"| {r['level']:.0%} | {r['loss']:.3f} | {r['top1']:.2f} | {r['top5']:.2f} |")

    results["strategy"] = {s: generation(16, s) for s in STRATEGIES}
    lines += ["", "## 7.4 Decoding strategy (16 steps)", "", *generation_table("Strategy", results["strategy"])]

    # the same numbers for real text, so the generated ones have something to be compared with
    real = clean_windows(val, 64, 100)
    texts = [sp.decode(w) for w in real.tolist()]
    results["real_text"] = {"distinct1": distinct(texts, 1), "distinct2": distinct(texts, 2),
                            "gpt_loss": gpt_loss(gpt, real.to(device))}
    r = results["real_text"]
    lines += ["", f"Real validation text: Distinct-1 {r['distinct1']:.1f}, Distinct-2 {r['distinct2']:.1f}, "
              f"MiniGPT loss {r['gpt_loss']:.2f}"]

    (OUT / "experiments.json").write_text(json.dumps(results, indent=2))
    (OUT / "experiments.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
