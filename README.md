<div align="center">

<img src="streamlit_app/assets/logo.svg" width="64" alt="logo" />

# Urdu Language Models from Scratch

**Two small models that write Urdu, trained from random weights on the same corpus and tokenizer.**

🚀 **[Live demo](https://urdu-minigpt.streamlit.app)** — one web app, switch between the two models at the top

![python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SentencePiece](https://img.shields.io/badge/SentencePiece-Unigram-4338CA)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://urdu-minigpt.streamlit.app)

</div>

## Choose a model

| | 🪶 **MiniGPT** | 🎲 **Urdu DiffusionLM** |
|---|---|---|
| Assignment | 3 | 4 |
| How it writes | left to right, one token at a time | starts from `[MASK]` and fills all of them in a few steps |
| Attention | causal | bidirectional |
| Can fill a gap in the middle | no | yes |
| Size | 6 layers · 256-dim · 5.8M parameters | 4 layers · 256-dim · 4.2M parameters |
| Main result | 17.5% next-token accuracy (test) | 13.2% masked-token accuracy (val) |
| **Try it** | **[Web app → MiniGPT](https://urdu-minigpt.streamlit.app/minigpt)** | **[Web app → DiffusionLM](https://urdu-minigpt.streamlit.app/diffusionlm)** |
| **Docs and commands** | **[src/README.md](src/README.md)** | **[diffusion/README.md](diffusion/README.md)** |
| Report | [report/report.pdf](report/report.pdf) | [report/assignment4/Report.pdf](report/assignment4/Report.pdf) |
| Results | [`results/`](results/) | [`results/diffusion/`](results/diffusion/) |

## Architecture

Both models share the data pipeline and the tokenizer. Each has its own code, results and report, and the web
app puts them behind one home page.

```mermaid
flowchart LR
    R["ALIF Urdu corpus"] --> C["Clean<br/>UTF-8 + NFC"]
    C --> T["Unigram tokenizer<br/>2,000 tokens"]
    T --> G["🪶 MiniGPT<br/>causal Transformer<br/>src/"]
    T --> M["+ [MASK] token<br/>ID 2000"]
    M --> D["🎲 DiffusionLM<br/>bidirectional Transformer<br/>diffusion/"]
    G -. baseline .-> D
    G --> W["Web app<br/>streamlit_app/"]
    D --> W
    W --> H["🏠 Home: pick a model"]
```

| Layer | Folder | Notes |
|---|---|---|
| Data + tokenizer | `src/clean_data.py`, `src/train_tokenizer.py`, `tokenizer/` | shared by both models |
| MiniGPT | `src/` | model, training, evaluation ([details](src/README.md)) |
| DiffusionLM | `diffusion/` | masking, model, sampler, experiments ([details](diffusion/README.md)) |
| Tests | `tests/` | `test_model.py` (MiniGPT), `test_diffusion.py` (DiffusionLM) |
| Web app | `streamlit_app/` | `app.py` → `views/home.py`, `views/minigpt_page.py`, `views/diffusion_page.py` |
| Reports | `report/`, `report/assignment4/` | one separate report per assignment |

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch sentencepiece "numpy<2" matplotlib pytest
```

MiniGPT (full steps in [src/README.md](src/README.md)):

```bash
python src/clean_data.py && python src/train_tokenizer.py && python src/encode_data.py
PYTHONPATH=src python src/train.py      # checkpoints/best.pt
PYTHONPATH=src python src/evaluate.py
```

DiffusionLM (needs the MiniGPT steps first; full steps in [diffusion/README.md](diffusion/README.md)):

```bash
python diffusion/mask_tokenizer.py      # add [MASK]
python diffusion/train_diffusion.py     # checkpoints/diffusion/best.pt
python diffusion/generate.py --text "پاکستان [MASK:12] میچ جیت لیا۔" --trace
```

Tests for both:

```bash
python -m pytest -q tests
```

## Web app

```bash
cd streamlit_app
pip install -r requirements.txt
./sync_assets.sh      # copy both models' code, tokenizers, checkpoints and results into the app
streamlit run app.py
```

| Page | Address | Shows |
|---|---|---|
| 🏠 Home | `/` | the two models side by side, a button for each |
| 🪶 MiniGPT | `/minigpt` | Try it · Tokenizer · Results · How it works |
| 🎲 Urdu DiffusionLM | `/diffusionlm` | Fill the gaps · Write from nothing · Forward noising · Results · How it works |

## Project structure

```
src/             MiniGPT (Assignment 3): cleaning, tokenizer, model, training, evaluation
diffusion/       Urdu DiffusionLM (Assignment 4): masking, model, training, sampling, experiments
streamlit_app/   web app with a home page and one page per model
tests/           tests for both models
tokenizer/       SentencePiece models (with and without [MASK])
scripts/         data audits and hyperparameter sweeps
data/            raw and cleaned text
results/         MiniGPT results; results/diffusion/ for DiffusionLM
report/          Assignment 3 report; report/assignment4/ for Assignment 4
docs/            design notes
assignment/      Assignment 4 handout
```

> **Best checkpoints are in the repo:** MiniGPT [`streamlit_app/assets/best.pt`](streamlit_app/assets/best.pt) (23 MB) ·
> DiffusionLM [`streamlit_app/assets/diffusion/best.pt`](streamlit_app/assets/diffusion/best.pt) (17 MB).
