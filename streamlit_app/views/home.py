"""Home page: pick one of the two models."""
import json
from pathlib import Path

import streamlit as st

from style import footer, hero

ASSETS = Path(__file__).parent.parent / "assets"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


gpt_test = load_json(ASSETS / "accuracy.json").get("test", {})
diff_train = load_json(ASSETS / "diffusion" / "training_best.json")
comp = load_json(ASSETS / "diffusion" / "comparison.json").get("results", {})
LOGO = (ASSETS / "logo.svg").read_text() if (ASSETS / "logo.svg").exists() else "🪶"

hero(LOGO, "Urdu Language Models",
     'Two small models that write Urdu, both trained from scratch. <span class="ur">ماڈل منتخب کریں</span>',
     ["📚 Same ALIF Urdu news corpus", "🧩 Same Unigram tokenizer", "🧠 No pretrained weights"])

gpt_acc = f"{gpt_test['top1_accuracy']:.1f}%" if gpt_test else "–"
diff_acc = f"{100 * diff_train['best']['val_acc']:.1f}%" if diff_train else "–"

left, right = st.columns(2, gap="large")
with left:
    st.markdown(f"""<div class="choice">
      <div class="icon">🪶</div><div class="tag">Assignment 3 · autoregressive</div><h3>MiniGPT</h3>
      <p>Writes from <b>right after your prompt</b>, one token at a time, like GPT.</p>
      <div class="flow">پاکستان <span class="arrow">←</span> کرکٹ <span class="arrow">←</span> ٹیم
           <span class="arrow">←</span> نے <span class="arrow">←</span> …</div>
      <ul><li>6 layers · 256-dim · causal attention · 5.8M parameters</li>
          <li>{gpt_acc} next-token accuracy on test</li>
          <li>Best for: continuing a sentence</li></ul>
    </div>""", unsafe_allow_html=True)
    if st.button("🪶 Use MiniGPT", type="primary", width="stretch"):
        st.switch_page("views/minigpt_page.py")
with right:
    st.markdown(f"""<div class="choice">
      <div class="icon">🎲</div><div class="tag">Assignment 4 · masked diffusion</div><h3>Urdu DiffusionLM</h3>
      <p>Starts from <b>[MASK]</b> tokens and fills them all in over a few steps.</p>
      <div class="flow">پاکستان <span class="mask">MASK</span> <span class="mask">MASK</span> جیت لیا۔
           <span class="arrow">&nbsp;before</span></div>
      <div class="flow">پاکستان <span class="new">نے میچ</span> جیت لیا۔ <span class="arrow">&nbsp;after</span></div>
      <ul><li>4 layers · 256-dim · bidirectional · 4.2M parameters</li>
          <li>{diff_acc} masked-token accuracy on val</li>
          <li>Best for: filling gaps anywhere in the text</li></ul>
    </div>""", unsafe_allow_html=True)
    if st.button("🎲 Use Urdu DiffusionLM", type="primary", width="stretch"):
        st.switch_page("views/diffusion_page.py")

st.markdown("##### Side by side")
gpt, d16 = comp.get("MiniGPT", {}), comp.get("DiffusionLM, 16 steps", {})


def cpu_speed(r):
    return f"{r['cpu']['chars_per_second']:,.0f}" if r else "–"


rows = [("How it writes", "left to right", "all positions, in steps"),
        ("Sees text after a gap", "no", "yes"),
        ("Fill a gap in the middle / write the start", "no", "yes"),
        ("Forward passes for 64 new tokens", "64", "16 (you choose)"),
        ("Characters per second (CPU)", cpu_speed(gpt), cpu_speed(d16)),
        ("Distinct-2, higher = less repetition", f"{gpt['distinct2']:.1f}" if gpt else "–",
         f"{d16['distinct2']:.1f}" if d16 else "–")]
table = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
st.markdown(f"""<div class="rcard"><table style="width:100%;border-collapse:collapse;font-size:.95rem">
  <tr style="text-align:left;color:#64748b"><th></th><th>🪶 MiniGPT</th><th>🎲 Urdu DiffusionLM</th></tr>
  {table}</table></div>""", unsafe_allow_html=True)
st.caption("Numbers are from 100 test prompts (Assignment 4 report, section 9). "
           "Switch models any time with the bar at the top.")

footer("Assignment 3 + 4 · Urdu MiniGPT and DiffusionLM · your text is processed in memory and not stored")
