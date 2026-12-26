"""DiffusionLM page (Assignment 4): start from [MASK] tokens and fill them in over a few steps."""
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import sentencepiece as spm
import streamlit as st
import torch

from corruption import T, corrupt, mask_prob
from diffusion_model import load_model
from mask_tokenizer import MASK_ID
from sampler import STRATEGIES, denoise
from style import banner, card, chips, footer, hero

ASSETS = Path(__file__).parent.parent / "assets" / "diffusion"
DEVICE = "cpu"  # on our laptop the cpu was faster than mps for batch size 1


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_tokenizer():
    return spm.SentencePieceProcessor(model_file=str(ASSETS / "urdu_unigram_mask.model"))


@st.cache_resource
def load_diffusion():
    return load_model(ASSETS / "best.pt", DEVICE)


@st.cache_data
def load_json(name):
    p = ASSETS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def encode_with_masks(sp, text):
    """'text [MASK:n] text' -> token IDs with n mask tokens (same as diffusion/generate.py)."""
    ids = []
    for part in re.split(r"(\[MASK:\d+\])", text):
        if part.startswith("[MASK:"):
            ids += [MASK_ID] * int(part[6:-1])
        elif part.strip():
            ids += sp.encode(part.strip())
    return ids


def urdu(ids, highlight=None):
    """Urdu text built piece by piece: masks are grey boxes, tokens the model wrote are blue."""
    # group neighbouring tokens of the same kind, so a word split into pieces stays joined
    groups = []
    for i, tok in enumerate(ids):
        if tok == MASK_ID:
            groups.append(["mask", " MASK"])
            continue
        kind = "new" if highlight is not None and highlight[i] else "plain"
        piece = sp.id_to_piece(tok).replace("▁", " ")
        if groups and groups[-1][0] == kind:
            groups[-1][1] += piece
        else:
            groups.append([kind, piece])
    out = ""
    for kind, text in groups:
        space = " " if text.startswith(" ") else ""
        text = html.escape(text.strip())
        out += space + (text if kind == "plain" else f'<span class="{kind}">{text}</span>')
    return f'<div class="urdu">{out}</div>'


sp = load_tokenizer()
model = load_diffusion()
train = load_json("training_best.json") or {}
comp = load_json("comparison.json") or {}
n_params = sum(p.numel() for p in model.parameters())
cfg = model.cfg
val_acc = train.get("best", {}).get("val_acc")
LOGO = (ASSETS.parent / "logo.svg").read_text() if (ASSETS.parent / "logo.svg").exists() else "🪶"

# ---------------------------------------------------------------- hero
hero(LOGO, "Urdu DiffusionLM",
     'A masked diffusion model that fills in Urdu text — trained from scratch. '
     '<span class="ur">خالی جگہ پُر کریں</span>',
     [f"🧩 Unigram · {sp.get_piece_size():,} tokens with [MASK]",
      f"🧠 {n_params / 1e6:.1f}M parameters · no pretrained weights",
      f"🎲 T = {T} · bidirectional attention",
      f"📊 {100 * val_acc:.1f}% masked-token accuracy on val" if val_acc else "📊 val results"])

tab_fill, tab_write, tab_noise, tab_res, tab_how = st.tabs(
    ["🪶 Fill the gaps", "✍️ Write from nothing", "🎲 Forward noising", "📊 Results", "⚙️ How it works"])


def settings(key):
    """Sampling settings in a popover, like the MiniGPT app. key keeps the widgets of each tab apart."""
    strategy = st.selectbox("Unmasking strategy", STRATEGIES, index=1, key=f"{key}_strategy",
                            help="random: unmask random positions. confidence: keep the surest tokens first. "
                                 "remask: like confidence, but earlier tokens can be hidden again.")
    steps = st.slider("Denoising steps", 1, 64, 16, key=f"{key}_steps", help="Fewer steps = faster.")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.8, 0.05, key=f"{key}_temp",
                            help="Lower = safer, higher = more creative. 0 = always the top token.")
    top_k = st.slider("Top-k", 1, 200, 50, 5, key=f"{key}_topk", help="Sample only from the k most likely tokens.")
    seed = st.number_input("Seed", 0, 99999, 42, key=f"{key}_seed", help="Same seed + settings = same text.")
    return dict(strategy=strategy, steps=steps, temperature=temperature, top_k=top_k, seed=seed)


def run(ids, s):
    torch.manual_seed(int(s["seed"]))
    t0 = time.time()
    with st.spinner("Denoising…"):
        out, trace = denoise(model, torch.tensor([ids], device=DEVICE), s["steps"], s["strategy"],
                             s["temperature"], s["top_k"])
    return dict(ids=ids, out=out[0].tolist(), trace=trace, ms=(time.time() - t0) * 1000, strategy=s["strategy"])


def show_result(key, res):
    filled = [t == MASK_ID for t in res["ids"]]
    banner(f"✅ Filled {sum(filled)} masks in {len(res['trace'])} steps",
           f"DiffusionLM {n_params / 1e6:.1f}M · {res['strategy']} · {DEVICE.upper()} · {res['ms']:.0f} ms")
    c1, c2 = st.columns(2)
    c1.markdown(card("🎲 Input", urdu(res["ids"])), unsafe_allow_html=True)
    c2.markdown(card("📝 Output <small style='color:#64748b;font-weight:500'>(blue = written by the model)</small>",
                     urdu(res["out"], filled)), unsafe_allow_html=True)
    with st.expander("🔍 Step-by-step trace"):
        n = len(res["trace"])
        step = st.slider("Step", 1, n, n, key=f"{key}_step") if n > 1 else 1
        s = res["trace"][step - 1]
        new = [a == MASK_ID and b != MASK_ID for a, b in zip(res["ids"], s["ids"])]
        st.markdown(f'<div class="stepinfo">step {s["step"]} of {n} · t = {s["t"]} · '
                    f'masks left = {s["masks_left"]}</div>' + urdu(s["ids"], new), unsafe_allow_html=True)


# ---------------------------------------------------------------- fill the gaps
EXAMPLES = {"🏏 Middle gap": "پاکستان کرکٹ ٹیم نے [MASK:8] جیت لیا۔",
            "🎤 Missing start": "[MASK:10] وزیر اعظم نے کہا کہ حکومت عوام کی خدمت کرے گی۔",
            "🏛️ Two gaps": "حکومت نے [MASK:6] کا اعلان کیا [MASK:6] عوام کو فائدہ ہوگا۔",
            "🌆 Continue": "لاہور میں آج [MASK:20]"}


def _pick_example():
    choice = st.session_state.get("dl_ex_pick")
    if choice:
        st.session_state["fill_text"] = EXAMPLES[choice]


def _clear():
    st.session_state["fill_text"] = ""
    st.session_state["dl_ex_pick"] = None
    st.session_state.pop("fill", None)


with tab_fill:
    st.markdown("Try an example")
    st.pills("examples", list(EXAMPLES), key="dl_ex_pick", on_change=_pick_example, label_visibility="collapsed")
    st.session_state.setdefault("fill_text", EXAMPLES["🏏 Middle gap"])
    text = st.text_area("text", key="fill_text", height=120, label_visibility="collapsed",
                        placeholder="اردو جملہ لکھیں اور خالی جگہ پر [MASK:5] لکھیں… (n = number of missing tokens)")
    b1, b2, b3 = st.columns([2.1, 1, 1.45])
    go = b1.button("🪶 Fill the gaps", type="primary", width="stretch")
    b2.button("Clear", width="stretch", on_click=_clear)
    with b3.popover("⚙️ Settings", width="stretch"):
        fill_settings = settings("fill")

    if go:
        ids = encode_with_masks(sp, text)
        if MASK_ID not in ids:
            st.error("Add at least one gap, for example [MASK:5].")
        elif len(ids) > cfg.block_size:
            st.error(f"Too long: {len(ids)} tokens, the model sees at most {cfg.block_size}.")
        else:
            st.session_state["fill"] = run(ids, fill_settings)

    if "fill" in st.session_state:
        show_result("fill", st.session_state["fill"])
    else:
        st.markdown('<p class="hint">Write <code>[MASK:n]</code> where n tokens are missing — in the middle, '
                    'at the start or at the end. The rest of your text never changes.</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------- write from nothing
with tab_write:
    b1, b2 = st.columns([3.55, 1.45])
    length = b1.slider("Length (tokens)", 8, cfg.block_size, 48)
    with b2.popover("⚙️ Settings", width="stretch"):
        write_settings = settings("write")
    if st.button("✍️ Write Urdu text", type="primary"):
        st.session_state["write"] = run([MASK_ID] * length, write_settings)
    if "write" in st.session_state:
        show_result("write", st.session_state["write"])
    else:
        st.markdown('<p class="hint">Starts from a sequence that is all [MASK] and writes every token. '
                    'With no context the model often sticks to one topic.</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------- forward noising
with tab_noise:
    sentence = st.text_area("sentence", "پاکستان کرکٹ ٹیم نے میچ جیت لیا۔ کھلاڑیوں نے بہت محنت کی۔",
                            height=100, label_visibility="collapsed")
    c1, c2, c3 = st.columns([1.2, 2, 1])
    schedule = c1.radio("Schedule", ["linear", "cosine"], horizontal=True)
    t = c2.slider("Timestep t", 0, T, 50)
    noise_seed = c3.number_input("Noise seed", 0, 99999, 0)
    ids = sp.encode(sentence.strip())
    if ids:
        prob = mask_prob(torch.tensor([t]), schedule)
        xt, _, mask = corrupt(torch.tensor([ids]), prob, torch.Generator().manual_seed(int(noise_seed)))
        xt = xt[0].tolist()
        banner(f"🎲 Masked {mask.sum().item()} of {len(ids)} tokens",
               f"{schedule} schedule · t = {t} · m(t) = {prob.item():.2f}")
        c1, c2 = st.columns(2)
        c1.markdown(card("🔤 Clean tokens x₀", chips(sp.encode(sentence.strip(), out_type=str), ids)),
                    unsafe_allow_html=True)
        c2.markdown(card(f"🎲 Noised x<sub>{t}</sub>", urdu(xt)), unsafe_allow_html=True)
        b1, b2 = st.columns([2.1, 2.45])
        if b1.button("🪶 Denoise it back", type="primary", width="stretch"):
            if mask.sum() == 0:
                st.warning("Nothing is masked at this t — move the slider up.")
            else:
                st.session_state["noise"] = run(xt, dict(strategy="confidence", steps=16, temperature=0.8,
                                                         top_k=50, seed=42))
        if st.session_state.get("noise") and st.session_state["noise"]["ids"] == xt:
            show_result("noise", st.session_state["noise"])
    st.image(str(ASSETS / "schedules.png"), caption="Fraction of tokens masked at each t", width=560)

# ---------------------------------------------------------------- results
with tab_res:
    if train:
        b = train["best"]
        st.markdown(f"""<div class="mgrid">
          <div class="mcard"><div class="k">Val masked loss</div><div class="v">{b['val_loss']:.3f}</div></div>
          <div class="mcard"><div class="k">Val masked accuracy</div><div class="v">{100 * b['val_acc']:.1f}%</div>
               <div class="d">random guess = 0.05%</div></div>
          <div class="mcard"><div class="k">Best step</div><div class="v">{b['step']:,}</div></div>
          <div class="mcard"><div class="k">Training time</div><div class="v">{train['training_minutes']} min</div></div>
        </div>""", unsafe_allow_html=True)
        st.markdown("##### Training curve")
        h = pd.DataFrame(train["history"]).set_index("step")[["train_loss", "val_loss"]]
        h.columns = ["Train loss", "Val loss"]
        st.line_chart(h, height=300, color=["#2563eb", "#f97316"])
        st.caption(f"Loss on masked tokens only · linear schedule · trained on {train['hardware'].split(',')[0]}")
    if comp:
        st.markdown("##### MiniGPT vs DiffusionLM (100 test prompts, 64 new tokens)")
        rows = {}
        for name, r in comp["results"].items():
            rows[name] = {"BLEU": r["bleu"], "ROUGE-L": r["rouge_l"], "Distinct-1": r["distinct1"],
                          "Distinct-2": r["distinct2"], "MiniGPT loss of text": r["gpt_loss"],
                          "Forward passes": r["passes"], "Latency CPU (ms)": r["cpu"]["latency_ms"],
                          "Chars / s CPU": r["cpu"]["chars_per_second"]}
        st.dataframe(pd.DataFrame(rows).T.round(2), width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(ASSETS / "loss_curve.png"), caption="Linear vs cosine (pilot runs)")
    c2.image(str(ASSETS / "attention.png"), caption="Bidirectional attention of one head")

# ---------------------------------------------------------------- how it works
with tab_how:
    steps = [
        ("1 · Mask", "The Assignment 3 Unigram tokenizer gets one new token, <b>[MASK]</b> (ID 2000). "
                     "All old IDs stay the same."),
        ("2 · Noise", f"For a timestep t from 1 to {T}, each token is hidden with probability m(t) "
                      "(linear or cosine schedule)."),
        ("3 · Train", f"A {cfg.n_layer}-layer, {cfg.n_embd}-dim Transformer with <b>bidirectional</b> attention "
                      "and a timestep embedding predicts the hidden tokens. Loss on masked positions only."),
        ("4 · Denoise", "Start from masks, predict all of them, keep some and hide the rest again. "
                        "Repeat for a few steps until nothing is masked."),
    ]
    cols = st.columns(4)
    for c, (title, body) in zip(cols, steps):
        c.markdown(card(title, f'<div style="color:#475569;font-size:.95rem">{body}</div>'),
                   unsafe_allow_html=True)
    st.caption("Unlike MiniGPT, which writes one token at a time from left to right, the diffusion model fills "
               "many positions per step and can use text on both sides of a gap.")

footer(f'Runs on {DEVICE.upper()} · checkpoint step {train.get("best", {}).get("step")} · '
       'your text is processed in memory and not stored')
