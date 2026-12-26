"""Urdu language models - one web app, two models.

Run from this folder:   streamlit run app.py
Home lets you choose a model; the bar at the top switches between them.
Assets (tokenizers, checkpoints, result files) are copied in by ./sync_assets.sh
"""
from pathlib import Path

import streamlit as st

from style import apply_style

ASSETS = Path(__file__).parent / "assets"

st.set_page_config(page_title="Urdu Language Models", page_icon=str(ASSETS / "logo.svg"), layout="wide",
                   initial_sidebar_state="collapsed")
apply_style()

home = st.Page("views/home.py", title="Home", icon="🏠", default=True)
minigpt = st.Page("views/minigpt_page.py", title="MiniGPT", icon="🪶", url_path="minigpt")
diffusion = st.Page("views/diffusion_page.py", title="Urdu DiffusionLM", icon="🎲", url_path="diffusionlm")

st.navigation([home, minigpt, diffusion], position="top").run()
