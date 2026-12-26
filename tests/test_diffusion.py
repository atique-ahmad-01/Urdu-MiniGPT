"""Checks for the diffusion model (Assignment 4)."""
import sys

import pytest
import torch

sys.path.insert(0, "diffusion")
from corruption import T, corrupt, corrupt_random_t, mask_prob, timestep_for  # noqa: E402
from diffusion_model import DiffusionConfig, DiffusionLM, masked_loss  # noqa: E402
from mask_tokenizer import MASK_ID, PAD_ID, PROTECTED, VOCAB_SIZE, load_tokenizer  # noqa: E402
from sampler import STRATEGIES, denoise  # noqa: E402


def random_text(*shape):
    return torch.randint(4, 2000, shape)  # normal tokens only


def test_tokenizer_keeps_old_ids():
    import sentencepiece as spm
    old = spm.SentencePieceProcessor(model_file="tokenizer/urdu_unigram.model")
    new = load_tokenizer()
    assert [old.id_to_piece(i) for i in range(2000)] == [new.id_to_piece(i) for i in range(2000)]
    assert new.id_to_piece(MASK_ID) == "[MASK]"


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_schedules(schedule):
    m = mask_prob(torch.arange(0, T + 1), schedule)
    assert abs(m[0]) < 1e-6 and abs(m[-1] - 1) < 1e-6
    assert (m[1:] > m[:-1]).all()
    for t in range(1, T + 1):
        assert timestep_for(m[t].item(), schedule) == t


def test_corruption_keeps_special_tokens():
    x = random_text(8, 128)
    x[:, 5] = 2
    x[:, 100:] = PAD_ID
    xt, target, mask = corrupt(x, torch.ones(8))
    special = torch.isin(x, torch.tensor(PROTECTED))
    assert torch.equal(target, x)
    assert torch.equal(xt[special], x[special])
    assert (xt[~special] == MASK_ID).all() and torch.equal(mask, ~special)


def test_model_shape_and_loss_only_on_masked():
    model = DiffusionLM().eval()
    x0 = random_text(2, 16)
    xt, x0, mask, t = corrupt_random_t(x0)
    logits = model(xt, t)
    assert logits.shape == (2, 16, VOCAB_SIZE)
    # changing the target of a visible token must not change the loss
    other = torch.where(mask, x0, (x0 + 1) % 2000)
    assert masked_loss(logits, x0, mask) == masked_loss(logits, other, mask)


def test_empty_mask_is_safe():
    model = DiffusionLM()
    x = random_text(2, 16)
    loss = masked_loss(model(x, torch.tensor([1, 1])), x, torch.zeros_like(x, dtype=torch.bool))
    loss.backward()
    assert loss.item() == 0


def test_later_token_changes_earlier_mask():
    model = DiffusionLM().eval()
    a = random_text(1, 10)
    a[0, 2] = MASK_ID
    b = a.clone()
    b[0, 8] = 4 + (b[0, 8] + 1) % 1996
    t = torch.tensor([10])
    assert not torch.allclose(model(a, t)[0, 2], model(b, t)[0, 2], atol=1e-5)


def test_padding_has_no_effect():
    model = DiffusionLM().eval()
    a = random_text(1, 10)
    b = torch.cat([a, torch.full((1, 6), PAD_ID)], dim=1)
    t = torch.tensor([10])
    assert torch.allclose(model(a, t)[0], model(b, t)[0, :10], atol=1e-5)


def test_can_memorize_one_batch():
    torch.manual_seed(0)
    cfg = DiffusionConfig()
    cfg.dropout, cfg.n_layer = 0.0, 2
    model = DiffusionLM(cfg)
    xt, x0, mask = corrupt(random_text(4, 32), torch.full((4,), 0.5))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(150):
        loss = masked_loss(model(xt, torch.full((4,), 50)), x0, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("steps", [1, 7, 64])
def test_denoise_fills_masks_and_keeps_input(strategy, steps):
    model = DiffusionLM().eval()
    x = random_text(2, 20)
    x[:, 5:15] = MASK_ID
    given = x != MASK_ID
    out, trace = denoise(model, x, steps=steps, strategy=strategy)
    assert torch.equal(out[given], x[given])
    assert not torch.isin(out, torch.tensor(PROTECTED + [MASK_ID])).any()
    left = [s["masks_left"] for s in trace]
    assert left[-1] == 0 and left == sorted(left, reverse=True)


def test_remask_can_revise_tokens():
    torch.manual_seed(0)
    model = DiffusionLM().eval()
    x = torch.full((1, 40), MASK_ID)
    _, trace = denoise(model, x, steps=10, strategy="remask")
    changed = 0
    for a, b in zip(trace, trace[1:]):
        a, b = torch.tensor(a["ids"]), torch.tensor(b["ids"])
        changed += ((a != MASK_ID) & (a != b)).sum().item()
    assert changed > 0
