"""Part 5: reverse diffusion. Start from masks and fill them in over several steps."""
import time

import torch
import torch.nn.functional as F

from corruption import timestep_for
from mask_tokenizer import MASK_ID, PROTECTED

STRATEGIES = ["random", "confidence", "remask"]


@torch.no_grad()
def predict(model, x, t, temperature, top_k):
    """Sample a token for every position. Returns the tokens and how sure the model was of each."""
    logits = model(x, torch.full((x.size(0),), t, device=x.device))
    logits[..., PROTECTED + [MASK_ID]] = float("-inf")  # never write these as text
    probs = F.softmax(logits, dim=-1)
    if temperature == 0:
        tokens = logits.argmax(-1)
    else:
        logits = logits / temperature
        smallest = logits.topk(top_k, dim=-1).values[..., [-1]]
        logits = logits.masked_fill(logits < smallest, float("-inf"))
        flat = F.softmax(logits, dim=-1).view(-1, logits.size(-1))
        tokens = torch.multinomial(flat, 1).view(x.shape)
    return tokens, probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def denoise(model, x, steps=16, strategy="confidence", temperature=0.8, top_k=50, schedule="linear"):
    """Fill every [MASK] in x [B, L]. All other tokens in x are the user's and never change.
    Each row must have the same number of masks. Returns the result and a trace of the first row."""
    x = x.clone()
    to_fill = x == MASK_ID
    total = to_fill[0].sum().item()
    assert total > 0 and (to_fill.sum(1) == total).all()
    steps = min(steps, total)
    conf = torch.zeros(x.shape, device=x.device)  # confidence of each generated token
    trace, start, masks_left = [], time.time(), total

    for step in range(1, steps + 1):
        t = timestep_for(masks_left / x.size(1), schedule)  # current noise level
        tokens, new_conf = predict(model, x, t, temperature, top_k)

        # put a guess in every masked position, then decide which ones to hide again
        masked = x == MASK_ID
        x = torch.where(masked, tokens, x)
        conf = torch.where(masked, new_conf, conf)
        masks_left = total * (steps - step) // steps  # goes down evenly, 0 at the last step

        if strategy == "random":
            score = torch.rand(x.shape, device=x.device).masked_fill(~masked, 2.0)
        elif strategy == "confidence":
            score = conf.masked_fill(~masked, 2.0)   # tokens from earlier steps are final
        else:
            score = conf.masked_fill(~to_fill, 2.0)  # tokens from earlier steps can be hidden again
        if masks_left > 0:
            hide = score.topk(masks_left, dim=1, largest=False).indices
            x = x.scatter(1, hide, MASK_ID)
            conf = conf.scatter(1, hide, 0.0)

        trace.append({"step": step, "t": t, "masks_left": masks_left, "ids": x[0].tolist(),
                      "confidence": [round(c, 3) for c in conf[0].tolist()],
                      "seconds": round(time.time() - start, 4)})
    return x, trace
