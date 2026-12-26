<div align="center">

<img src="streamlit_app/assets/logo.svg" width="64" alt="logo" />

# Urdu Language Models from Scratch

**Two small models that write Urdu — MiniGPT and Urdu DiffusionLM — trained from random weights.**

🚀 **[Live demo](https://urdu-minigpt.streamlit.app)** · 🪶 [MiniGPT](https://urdu-minigpt.streamlit.app/minigpt) · 🎲 [Urdu DiffusionLM](https://urdu-minigpt.streamlit.app/diffusionlm)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SentencePiece](https://img.shields.io/badge/SentencePiece-Unigram-4338CA)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

</div>

## Architecture

Both models share the data pipeline and the tokenizer. **MiniGPT is the baseline:** Urdu DiffusionLM adds one
`[MASK]` token to the same tokenizer, trains a new model from random weights, and is compared against MiniGPT
on the same test set.

```mermaid
flowchart LR
    R["ALIF Urdu corpus"] --> C["Clean<br/>UTF-8 + NFC"]
    C --> T["Unigram tokenizer<br/>2,000 tokens"]
    T --> G["🪶 MiniGPT · baseline<br/>causal Transformer<br/>src/"]
    T --> M["+ [MASK] token<br/>ID 2000"]
    M --> D["🎲 Urdu DiffusionLM<br/>bidirectional Transformer<br/>diffusion/"]
    G -. "baseline for comparison" .-> D
    G --> W["Web app<br/>streamlit_app/"]
    D --> W
    W --> H["🏠 Home: pick a model"]
```

## Reports

| | Report | Code and commands |
|---|---|---|
| 🪶 MiniGPT (Assignment 3, baseline) | [report/report.pdf](report/report.pdf) | [src/README.md](src/README.md) |
| 🎲 Urdu DiffusionLM (Assignment 4) | [report/assignment4/Report.pdf](report/assignment4/Report.pdf) | [diffusion/README.md](diffusion/README.md) |
