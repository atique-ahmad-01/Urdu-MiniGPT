"""The Assignment 3 baseline: load it, complete prompts with it, and score text with it."""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from model import Config, MiniGPT  # noqa: E402

from mask_tokenizer import PROTECTED  # noqa: E402


def load_minigpt(device):
    model = MiniGPT(Config()).to(device)
    model.load_state_dict(torch.load("checkpoints/best.pt", map_location=device)["model"])
    return model.eval()


@torch.no_grad()
def complete(model, prompt, new_tokens, temperature=0.8, top_k=50):
    """Same sampling as MiniGPT.generate, but for a batch and without special tokens,
    so that both models write exactly the same number of tokens."""
    x = prompt
    for _ in range(new_tokens):
        logits = model(x)[0][:, -1]
        logits[:, PROTECTED] = float("-inf")
        logits = logits / temperature
        smallest = logits.topk(top_k, dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < smallest, float("-inf"))
        x = torch.cat([x, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
    return x


@torch.no_grad()
def gpt_loss(model, x):
    """How surprising MiniGPT finds a text. Lower = closer to the news text it knows."""
    return model(x[:, :-1].contiguous(), x[:, 1:].contiguous())[1].item()
