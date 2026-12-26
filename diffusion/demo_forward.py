"""Demos for parts 1-3: tokenizer example, schedules, masking check, attention check, tensor shapes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from corruption import T, can_be_masked, corrupt, mask_prob
from data import all_windows, load_split
from diffusion_model import load_model
from mask_tokenizer import EOS_ID, MASK_ID, PAD_ID, load_tokenizer

OUT = Path("results/diffusion")
SENTENCE = "پاکستان کرکٹ ٹیم نے میچ جیت لیا۔ کھلاڑیوں نے بہت محنت کی۔"
LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]

torch.manual_seed(42)
sp = load_tokenizer()
model = load_model("checkpoints/diffusion/best.pt", "cpu")
lines = ["# Forward diffusion and model checks", ""]


def show(ids):
    return " ".join(sp.id_to_piece(i) for i in ids)


# 1.3 tokenizer example and 2.3 the same sentence at five masking levels
ids = sp.encode(SENTENCE) + [EOS_ID]
lines += ["## Tokenizer example", "", f"- Sentence: {SENTENCE}", f"- Pieces: `{show(ids)}`",
          f"- IDs: `{ids}`", ""]
lines += ["## Masking levels", "", "| m | Corrupted IDs | Pieces | Decoded |", "|---:|---|---|---|"]
x = torch.tensor([ids])
for p in LEVELS:
    xt = corrupt(x, torch.tensor([p]))[0][0].tolist()
    lines.append(f"| {p:.0%} | `{xt}` | `{show(xt)}` | {sp.decode(xt)} |")

# 2.3 observed fractions on all validation windows (the last window has padding)
windows = all_windows(load_split("val"), 128)
allowed = can_be_masked(windows)
lines += ["", "## Observed masking fraction", "",
          f"{len(windows)} validation windows, {allowed.sum().item():,} normal tokens, "
          f"{(~allowed).sum().item()} protected tokens ({(windows == PAD_ID).sum().item()} padding).", "",
          "| Wanted | Observed | Lowest window | Highest window | Protected tokens changed |",
          "|---:|---:|---:|---:|---:|"]
for p in LEVELS:
    xt, _, mask = corrupt(windows, torch.full((len(windows),), p))
    per_window = mask.sum(1) / allowed.sum(1)
    changed = (xt != windows)[~allowed].sum().item()
    lines.append(f"| {p:.0%} | {mask.sum() / allowed.sum():.2%} | {per_window.min():.1%} | "
                 f"{per_window.max():.1%} | {changed} |")

# 2.2 schedule plot
t = torch.arange(0, T + 1)
plt.figure(figsize=(6, 3.6))
plt.plot(t, mask_prob(t, "linear"), label="linear: t/T")
plt.plot(t, mask_prob(t, "cosine"), label="cosine: 1 - cos²(πt/2T)")
plt.xlabel("timestep t")
plt.ylabel("masking probability m(t)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "schedules.png", dpi=200)

# 3.1 five tokens, the second one is masked, then change only the last one
a = torch.tensor([sp.encode(SENTENCE)[:5]])  # پاکستان کرکٹ ٹیم نے میچ
a[0, 1] = MASK_ID
b = a.clone()
b[0, 4] = sp.piece_to_id("▁حکومت")
step = torch.tensor([20])
pa = model(a, step)[0, 1].softmax(-1)
att = model.blocks[-1].attn.weights[0].mean(0)  # last block, average of the four heads
pb = model(b, step)[0, 1].softmax(-1)
lines += ["", "## Five-token attention matrix (last block, mean of heads)", "",
          "| | " + " | ".join(sp.id_to_piece(i) for i in a[0].tolist()) + " |", "|---|" + "---:|" * 5]
for i, row in zip(a[0].tolist(), att.tolist()):
    lines.append(f"| {sp.id_to_piece(i)} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
lines += ["", "Changing token 5 changes the prediction at the masked position 2 (eval mode):", ""]
for name, seq, p in [("before", a, pa), ("after", b, pb)]:
    best = ", ".join(f"{sp.id_to_piece(i)} {p[i]:.3f}" for i in p.topk(3).indices.tolist())
    lines.append(f"- {name}: `{show(seq[0].tolist())}` → {best}")
lines.append(f"- total change in probability: {(pa - pb).abs().sum() / 2:.3f}")

plt.figure(figsize=(3.8, 3.4))
plt.imshow(att, cmap="Blues", vmin=0)
for i in range(5):
    for j in range(5):
        plt.text(j, i, f"{att[i, j]:.2f}", ha="center", va="center",
                 color="white" if att[i, j] > 0.6 * att.max() else "black", fontsize=8)
labels = ["1", "2 [M]", "3", "4", "5"]
plt.xticks(range(5), labels)
plt.yticks(range(5), labels)
plt.xlabel("attends to")
plt.ylabel("position")
plt.tight_layout()
plt.savefig(OUT / "attention.png", dpi=200)

# 3.4 shapes
xt = windows[:32]
emb = model.tok_emb(xt)
logits = model(xt, torch.full((32,), 50))
lines += ["", "## Tensor shapes", "", f"- input IDs [B, L] = {list(xt.shape)}",
          f"- embeddings [B, L, D] = {list(emb.shape)}", f"- logits [B, L, V] = {list(logits.shape)}"]

(OUT / "forward_demo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
