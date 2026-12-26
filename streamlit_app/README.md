# Urdu Language Models — Streamlit app

One web app for both models. The home page shows them side by side; the bar at the top switches between them.

```bash
cd streamlit_app
pip install -r requirements.txt
./sync_assets.sh          # copy model code, tokenizers, checkpoints and results into this folder
streamlit run app.py
```

| Page | File | Tabs |
|---|---|---|
| 🏠 Home | `views/home.py` | pick a model, comparison table |
| 🪶 MiniGPT | `views/minigpt_page.py` | Try it · Tokenizer · Results · How it works |
| 🎲 Urdu DiffusionLM | `views/diffusion_page.py` | Fill the gaps · Write from nothing · Forward noising · Results · How it works |

```
app.py                 entry point: page setup, shared style, top navigation
style.py               shared CSS and small HTML helpers (hero, card, banner, chips)
views/                 one file per page
minigpt.py             copy of ../src/model.py
corruption.py, mask_tokenizer.py, diffusion_model.py, sampler.py   copies of ../diffusion/
assets/                MiniGPT tokenizer, checkpoint, results
assets/diffusion/      DiffusionLM tokenizer, checkpoint, results, plots
```

The model files are copies (refreshed by `sync_assets.sh`) so this folder can be deployed on its own, e.g. on
Streamlit Community Cloud with `streamlit_app/app.py` as the entry point.
