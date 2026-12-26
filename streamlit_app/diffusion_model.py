"""Part 3: the denoiser. Our Assignment 3 Transformer without the causal mask, plus a timestep embedding."""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from corruption import T
from mask_tokenizer import PAD_ID, VOCAB_SIZE


class DiffusionConfig:
    vocab_size = VOCAB_SIZE
    block_size = 128
    n_layer = 4
    n_head = 4
    n_embd = 256
    dropout = 0.1
    timesteps = T


class BidirectionalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.weights = None  # last attention matrix, kept only so we can look at it
        # distance penalty: head h lowers the score of a token d places away by d / 2^(h+1).
        # Without it, a new model spreads attention evenly and cannot find a masked token's neighbours.
        pos = torch.arange(cfg.block_size)
        distance = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
        slopes = 0.5 ** torch.arange(1, cfg.n_head + 1).float()
        self.register_buffer("bias", -slopes.view(-1, 1, 1) * distance, persistent=False)

    def forward(self, x, is_pad):
        B, L, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        # (B, L, D) -> (B, heads, L, head_size)
        q, k, v = [z.view(B, L, self.n_head, D // self.n_head).transpose(1, 2) for z in (q, k, v)]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1)) + self.bias[:, :L, :L]
        # MiniGPT hid the future here. Now only padding is hidden.
        att = att.masked_fill(is_pad.view(B, 1, 1, L), float("-inf"))
        att = F.softmax(att, dim=-1)
        self.weights = att.detach()
        y = (self.drop(att) @ v).transpose(1, 2).contiguous().view(B, L, D)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = BidirectionalAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ff = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, is_pad):
        x = x + self.attn(self.ln1(x), is_pad)
        x = x + self.ff(self.ln2(x))
        return x


class DiffusionLM(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or DiffusionConfig()
        cfg = self.cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.time_emb = nn.Embedding(cfg.timesteps + 1, cfg.n_embd)  # t = 1..T
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, xt, t):
        """xt: [B, L] corrupted IDs, t: [B] timesteps -> logits [B, L, V]"""
        pos = torch.arange(xt.size(1), device=xt.device)
        # the timestep vector is the same for every position of a sequence
        x = self.tok_emb(xt) + self.pos_emb(pos) + self.time_emb(t).unsqueeze(1)
        x = self.drop(x)
        is_pad = xt == PAD_ID
        for block in self.blocks:
            x = block(x, is_pad)
        return self.head(self.ln_f(x))


def masked_loss(logits, target, mask):
    """Cross-entropy averaged over the masked positions only."""
    target = target.masked_fill(~mask, -100)  # -100 = skip this position
    total = F.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1),
                            ignore_index=-100, reduction="sum")
    return total / mask.sum().clamp(min=1)  # clamp: with an empty mask the loss is 0, not 0/0


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    cfg = DiffusionConfig()
    for name, value in ckpt["config"].items():
        setattr(cfg, name, value)
    model = DiffusionLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def pick_device():
    if os.environ.get("DEVICE"):
        return os.environ["DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
