"""Part 2: forward diffusion. Replace tokens with [MASK] with probability m(t)."""
import math

import torch

from mask_tokenizer import MASK_ID, PROTECTED

T = 100  # number of diffusion timesteps


def mask_prob(t, schedule="linear"):
    """m(t) for a tensor of timesteps."""
    t = t.float()
    if schedule == "linear":
        return t / T
    return 1 - torch.cos(math.pi * t / (2 * T)) ** 2


def timestep_for(fraction, schedule="linear"):
    """Inverse of m(t): which timestep has this fraction of tokens masked?"""
    if schedule == "linear":
        t = T * fraction
    else:
        t = 2 * T / math.pi * math.acos(math.sqrt(1 - fraction))
    return min(max(round(t), 1), T)


def can_be_masked(x):
    """True for normal tokens, False for padding and the other special tokens."""
    return ~torch.isin(x, torch.tensor(PROTECTED, device=x.device))


def corrupt(x0, prob, generator=None):
    """Mask each allowed token of x0 [B, L] on its own; prob [B] is one probability per sequence.
    Returns the corrupted sequence, the targets (same as x0, not shifted) and the boolean mask."""
    noise = torch.rand(x0.shape, generator=generator, device=x0.device)
    mask = (noise < prob.view(-1, 1)) & can_be_masked(x0)
    xt = x0.masked_fill(mask, MASK_ID)
    return xt, x0, mask


def corrupt_random_t(x0, schedule="linear", generator=None):
    """Pick t from 1..T for each sequence, then corrupt with m(t). Also returns t."""
    t = torch.randint(1, T + 1, (x0.size(0),), generator=generator, device=x0.device)
    xt, target, mask = corrupt(x0, mask_prob(t, schedule), generator)
    return xt, target, mask, t
