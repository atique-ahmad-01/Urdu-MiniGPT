# 🎲 Urdu DiffusionLM (Assignment 4)

A masked diffusion language model on the same data and tokenizer as MiniGPT. Instead of writing left to right,
it starts from `[MASK]` tokens and fills them in over several steps. The weights start random; MiniGPT is only
the baseline.

🚀 **[Try it in the web app](https://urdu-minigpt.streamlit.app/diffusionlm)** · 📄 **[Report (PDF)](../report/assignment4/Report.pdf)** ·
📊 [Results](../results/diffusion/) · ⬅️ [Back to the main README](../README.md) · 🪶 [MiniGPT](../src/README.md)

## How it works

```mermaid
flowchart LR
    A["Token IDs"] --> B["Random masking<br/>m(t)"]
    B --> C["Bidirectional Transformer<br/>4 layers · 256-dim"]
    C --> D["Vocabulary logits"]
    D --> E["Fill some masks"]
    E -->|"until no masks are left"| C
```

1. **[MASK] token** – added to the Assignment 3 tokenizer as ID 2000; every old ID stays the same.
2. **Forward noising** – for t in 1..100 each token is hidden with probability m(t) (linear or cosine schedule).
3. **Model** – 4-layer Transformer with bidirectional attention, a padding mask and a timestep embedding.
4. **Loss** – cross-entropy on the masked positions only.
5. **Reverse diffusion** – start from masks, predict all of them, keep some and hide the rest again
   (random, confidence or remask strategy), until nothing is masked.

## Files

| File | What it does |
|---|---|
| `mask_tokenizer.py` | adds `[MASK]`, checks old IDs and encode/decode are unchanged |
| `corruption.py` | schedules m(t) and the masking |
| `data.py` | training windows and fixed validation windows |
| `diffusion_model.py` | bidirectional Transformer and the masked loss |
| `train_diffusion.py` | training with a fixed, reproducible validation corruption |
| `sampler.py` | reverse diffusion with the three strategies and the trace |
| `generate.py` | command-line generation with `[MASK:n]` gaps |
| `demo_forward.py`, `challenges.py`, `experiments.py`, `compare_gpt.py` | report figures, challenges, experiments 7.1–7.5 |
| `metrics.py`, `minigpt.py` | BLEU / ROUGE-L / Distinct-n, and MiniGPT as the baseline |

## Run it (from the project root)

Setup is the same as for [MiniGPT](../src/README.md), plus matplotlib. It needs the encoded data and `checkpoints/best.pt` from the MiniGPT pipeline. Run everything from the project root:

```bash
pip install torch sentencepiece "numpy<2" matplotlib pytest

python diffusion/mask_tokenizer.py       # add [MASK], check that old IDs are unchanged
python diffusion/train_diffusion.py      # checkpoints/diffusion/best.pt
python diffusion/demo_forward.py         # masking examples, schedules, attention, shapes
python diffusion/challenges.py           # traces and the five generation challenges

# schedule experiment: two short matched runs, then experiments 7.1-7.4
python diffusion/train_diffusion.py --schedule linear --steps 2000 --name pilot_linear
python diffusion/train_diffusion.py --schedule cosine --steps 2000 --name pilot_cosine
python diffusion/experiments.py
python diffusion/compare_gpt.py          # 7.5: MiniGPT vs DiffusionLM on the test set

python -m pytest -q tests
```

Generate text (`[MASK:n]` is a gap of n tokens):

```bash
python diffusion/generate.py --length 40
python diffusion/generate.py --text "پاکستان [MASK:12] میچ جیت لیا۔" --strategy remask --trace
```

Best checkpoints are in the repo (config stored inside each file):
DiffusionLM [`streamlit_app/assets/diffusion/best.pt`](../streamlit_app/assets/diffusion/best.pt) ·
MiniGPT [`streamlit_app/assets/best.pt`](../streamlit_app/assets/best.pt).
To use them without training, copy them to where the scripts look:

```bash
mkdir -p checkpoints/diffusion
cp streamlit_app/assets/diffusion/best.pt checkpoints/diffusion/best.pt
cp streamlit_app/assets/best.pt checkpoints/best.pt
```

Rebuild the report after a new run: `python report/assignment4/make_tables.py`, then run `xelatex Report.tex` twice
inside `report/assignment4/`.

## Results

4 blocks, 4 heads, 256-dim, context 128, T = 100, linear schedule — **4.2M parameters**, 8,000 steps (70 min on a laptop GPU).

| | MiniGPT | DiffusionLM (16 steps) |
|---|---:|---:|
| Validation masked-token accuracy (all noise levels) | n/a | 13.2% |
| Reconstruction at 25% / 100% masking (val, top-1) | n/a | 26.2% / 2.9% |
| Forward completion BLEU / ROUGE-L (test) | 0.60 / 10.4 | 0.60 / 10.8 |
| Distinct-2 (real text: 97.9) | 95.7 | 85.8 |
| Forward passes for 64 tokens | 64 | 16 |
| Characters per second (CPU, batch 1) | 252 | 1,561 |
| Fixed tokens kept | n/a | 100% |

- The diffusion model can fill gaps, write a missing beginning and keep fixed tokens; MiniGPT cannot.
- It is about 6× faster at 16 steps but repeats itself more, and with no context it falls into one topic.
- A plain bidirectional model stayed stuck at the word-frequency loss; a small fixed distance penalty in attention fixed it (see the report).
