"""Part 4: train the diffusion model on train, pick the best checkpoint on val. Test is not used here."""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch

from corruption import corrupt_random_t
from data import all_windows, load_split, random_batch
from diffusion_model import DiffusionConfig, DiffusionLM, masked_loss, pick_device

SEED = 42
VAL_SEED = 1234     # the validation masks are made once with this seed and reused at every check
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 0.3  # same as Assignment 3
WARMUP = 200
EVAL_EVERY = 250
PATIENCE = 8        # stop after 8 checks (2000 steps) without improvement


def lr_at(step, max_steps):
    warm = min(1.0, step / WARMUP)
    cosine = 0.5 * (1 + math.cos(math.pi * step / max_steps))
    return LR * warm * (0.1 + 0.9 * cosine)


def fixed_corruption(windows, schedule):
    """Corrupt some windows once with a fixed seed, so every check sees the same masks."""
    gen = torch.Generator().manual_seed(VAL_SEED)
    x0 = windows.repeat(2, 1)  # two different corruptions of each window
    return corrupt_random_t(x0, schedule, gen)


@torch.no_grad()
def evaluate(model, corrupted, device):
    """Loss and accuracy over all masked tokens."""
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    for xt, x0, mask, t in zip(*[c.split(64) for c in corrupted]):
        xt, x0, mask, t = xt.to(device), x0.to(device), mask.to(device), t.to(device)
        logits = model(xt, t)
        n = mask.sum().item()
        loss_sum += masked_loss(logits, x0, mask).item() * n
        correct += (logits.argmax(-1) == x0)[mask].sum().item()
        count += n
    model.train()
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", default="linear", choices=["linear", "cosine"])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--name", default="best", help="name of the checkpoint and the log")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = pick_device()
    cfg = DiffusionConfig()
    model = DiffusionLM(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    config = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")}
    print(f"{params:,} parameters, {args.schedule} schedule, {args.steps} steps on {device}", flush=True)

    train_data = load_split("train")
    val_set = fixed_corruption(all_windows(load_split("val"), cfg.block_size), args.schedule)
    train_windows = all_windows(train_data, cfg.block_size)
    train_set = fixed_corruption(train_windows[::8], args.schedule)  # small sample, to see overfitting

    ckpt_dir, out_dir = Path("checkpoints/diffusion"), Path("results/diffusion")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best, bad_checks = [], {"val_loss": float("inf")}, 0
    start = time.time()

    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps)
        x0 = random_batch(train_data, BATCH_SIZE, cfg.block_size)
        xt, x0, mask, t = [z.to(device) for z in corrupt_random_t(x0, args.schedule)]
        loss = masked_loss(model(xt, t), x0, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % EVAL_EVERY == 0:
            train_loss, train_acc = evaluate(model, train_set, device)
            val_loss, val_acc = evaluate(model, val_set, device)
            row = {"step": step, "train_loss": train_loss, "train_acc": train_acc,
                   "val_loss": val_loss, "val_acc": val_acc}
            history.append(row)
            print(f"step {step:5d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                  f"val acc {100 * val_acc:.2f}% | {time.time() - start:.0f}s", flush=True)
            if val_loss < best["val_loss"]:
                best, bad_checks = row, 0
                torch.save({"model": model.state_dict(), "config": config, "schedule": args.schedule, **row},
                           ckpt_dir / f"{args.name}.pt")
            else:
                bad_checks += 1
                if bad_checks >= PATIENCE:
                    print("Val loss stopped improving, stopping early.")
                    break

    minutes = (time.time() - start) / 60
    print(f"Best val loss {best['val_loss']:.4f} at step {best['step']}, {minutes:.1f} min")
    summary = {
        "schedule": args.schedule, "parameters": params, "training_minutes": round(minutes, 1),
        "hardware": f"{device}, {platform.platform()}", "torch": torch.__version__,
        "seed": SEED, "val_seed": VAL_SEED, "batch_size": BATCH_SIZE, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "warmup": WARMUP, "max_steps": args.steps, "steps_run": step,
        "config": config, "best": best, "history": history,
    }
    (out_dir / f"training_{args.name}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
