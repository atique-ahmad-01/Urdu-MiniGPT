"""Part 7.5: MiniGPT vs DiffusionLM on the same forward-completion prompts from the test set."""
import json
import time
from pathlib import Path

import torch

from data import all_windows, clean_windows, load_split
from diffusion_model import load_model, pick_device
from mask_tokenizer import MASK_ID, load_tokenizer
from metrics import bleu, distinct, rouge_l
from minigpt import complete, gpt_loss, load_minigpt
from sampler import denoise
from train_diffusion import evaluate, fixed_corruption

OUT = Path("results/diffusion")
PROMPT, NEW = 32, 64  # tokens given, tokens to write
SEEDS = [1, 2, 3]
TIMED = 10            # prompts used for timing, one at a time

device = pick_device()
sp = load_tokenizer()


def with_masks(prompt):
    gap = torch.full((prompt.size(0), NEW), MASK_ID, device=prompt.device)
    return torch.cat([prompt, gap], dim=1)


def writers(device):
    """The systems we compare: name -> (function, forward passes)."""
    gpt = load_minigpt(device)
    lm = load_model("checkpoints/diffusion/best.pt", device)
    return {
        "MiniGPT": (lambda p: complete(gpt, p, NEW), NEW),
        "DiffusionLM, 16 steps": (lambda p: denoise(lm, with_masks(p), 16)[0], 16),
        "DiffusionLM, 64 steps": (lambda p: denoise(lm, with_masks(p), 64)[0], 64),
    }


def quality(write, windows, refs, judge):
    rows, sample = [], None
    for seed in SEEDS:
        torch.manual_seed(seed)
        out = write(windows[:, :PROMPT])
        assert torch.equal(out[:, :PROMPT], windows[:, :PROMPT])
        texts = [sp.decode(o) for o in out[:, PROMPT:].tolist()]
        sample = sample or texts[::40]
        rows.append({"bleu": bleu(texts, refs), "rouge_l": rouge_l(texts, refs),
                     "distinct1": distinct(texts, 1), "distinct2": distinct(texts, 2),
                     "gpt_loss": gpt_loss(judge, out)})
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}, sample


def speed(write, windows):
    write(windows[:1, :PROMPT])  # warm-up, not timed
    chars, start = 0, time.time()
    for w in windows[:TIMED]:
        out = write(w[None, :PROMPT])
        chars += len(sp.decode(out[0, PROMPT:].tolist()))
    seconds = time.time() - start
    return {"latency_ms": 1000 * seconds / TIMED, "chars_per_second": chars / seconds}


def constraint_rate(lm):
    """Fix 8 random tokens in each of 100 sequences of 64 and count how many are still there."""
    windows = clean_windows(load_split("test"), 64, 100)
    x = torch.full_like(windows, MASK_ID)
    keep = torch.rand(windows.shape, generator=torch.Generator().manual_seed(0)).topk(8, dim=1).indices
    x = x.scatter(1, keep, windows.gather(1, keep))
    kept = {}
    for strategy in ["random", "confidence", "remask"]:
        torch.manual_seed(1)
        out = denoise(lm, x.to(device), 16, strategy)[0].cpu()
        kept[strategy] = 100 * (out.gather(1, keep) == windows.gather(1, keep)).float().mean().item()
    return kept


def main():
    test = load_split("test")
    windows = clean_windows(test, PROMPT + NEW, 100).to(device)
    refs = [sp.decode(w) for w in windows[:, PROMPT:].tolist()]
    judge = load_minigpt(device)
    lm = load_model("checkpoints/diffusion/best.pt", device)

    results, samples = {}, {}
    for name, (write, passes) in writers(device).items():
        results[name], samples[name] = quality(write, windows, refs, judge)
        results[name]["passes"] = passes
        results[name][device] = speed(write, windows)
    if device != "cpu":  # the same timing on the CPU
        for name, (write, _) in writers("cpu").items():
            results[name]["cpu"] = speed(write, windows.cpu())

    loss, acc = evaluate(lm, fixed_corruption(all_windows(test, 128), "linear"), device)
    lm.eval()
    extra = {"prompts": len(windows), "device": device, "masked_loss": loss, "masked_accuracy": 100 * acc,
             "constraints_kept": constraint_rate(lm),
             "minigpt_parameters": sum(p.numel() for p in judge.parameters()),
             "diffusion_parameters": sum(p.numel() for p in lm.parameters()),
             "minigpt_minutes": json.loads(Path("results/training.json").read_text())["training_minutes"],
             "diffusion_minutes": json.loads((OUT / "training_best.json").read_text())["training_minutes"]}

    names = list(results)
    devices = [device] if device == "cpu" else [device, "cpu"]
    na = " | n/a | {0} | {0} |"
    lines = ["# MiniGPT vs DiffusionLM (test set)", "",
             f"{len(windows)} prompts of {PROMPT} tokens, {NEW} new tokens, temperature 0.8, top-k 50, mean of 3 seeds. "
             f"Timing: batch size 1, {TIMED} prompts.", "",
             "| Metric | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names),
             f"| Parameters | {extra['minigpt_parameters']:,} | {extra['diffusion_parameters']:,} | same model |",
             f"| Training time (min) | {extra['minigpt_minutes']} (RTX 5070 Ti) | {extra['diffusion_minutes']} ({device}) | same model |"]
    for label, key in [("BLEU", "bleu"), ("ROUGE-L", "rouge_l"), ("Distinct-1", "distinct1"),
                       ("Distinct-2", "distinct2"), ("MiniGPT loss of the text", "gpt_loss"), ("Forward passes", "passes")]:
        fmt = "{:.0f}" if key == "passes" else "{:.2f}"
        lines.append(f"| {label} | " + " | ".join(fmt.format(results[n][key]) for n in names) + " |")
    for d in devices:
        lines.append(f"| Latency on {d} (ms) | " + " | ".join(f"{results[n][d]['latency_ms']:.0f}" for n in names) + " |")
        lines.append(f"| Characters per second on {d} | "
                     + " | ".join(f"{results[n][d]['chars_per_second']:.0f}" for n in names) + " |")
    lines += ["| Masked-token accuracy (%)" + na.format(f"{extra['masked_accuracy']:.2f}"),
              "| Fixed tokens kept (%)" + na.format(f"{extra['constraints_kept']['confidence']:.0f}"), "",
              f"Fixed tokens kept by strategy: {extra['constraints_kept']}", "", "## Examples", ""]
    for i in range(len(samples["MiniGPT"])):
        w = windows[40 * i].tolist()
        lines += [f"**Prompt {i + 1}:** {sp.decode(w[:PROMPT])}", "", f"- Original: {sp.decode(w[PROMPT:])}"]
        lines += [f"- {n}: {samples[n][i]}" for n in names] + [""]
    (OUT / "comparison.json").write_text(
        json.dumps({"results": results, "extra": extra, "samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
