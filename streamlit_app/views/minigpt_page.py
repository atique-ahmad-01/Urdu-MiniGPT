"""MiniGPT page (Assignment 3): write Urdu left to right, one token at a time."""
import html
import json
import time
from pathlib import Path

import pandas as pd
import sentencepiece as spm
import streamlit as st
import torch
import torch.nn.functional as F

from minigpt import Config, MiniGPT
from style import card, chips, footer, hero

ASSETS = Path(__file__).parent.parent / "assets"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_tokenizer():
    return spm.SentencePieceProcessor(model_file=str(ASSETS / "urdu_unigram.model"))


@st.cache_resource
def load_model():
    ckpt = torch.load(ASSETS / "best.pt", map_location=DEVICE)
    model = MiniGPT(Config()).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("step"), ckpt.get("val_loss")


@st.cache_data
def load_json(name):
    p = ASSETS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@torch.no_grad()
def generate(model, ids, max_new, temperature, top_k, rep_penalty, eos_id):
    idx = torch.tensor([ids], device=DEVICE)
    for _ in range(max_new):
        logits = model(idx[:, -model.cfg.block_size:])[0][:, -1, :]
        if rep_penalty != 1.0:  # down-weight tokens already in the text (stops "X X X" loops)
            seen = torch.unique(idx[0])
            vals = logits[0, seen]
            logits[0, seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        logits = logits / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)
        if nxt.item() == eos_id:
            break
    return idx[0].tolist()


sp = load_tokenizer()
model, best_step, best_val = load_model()
acc = load_json("accuracy.json") or {}
test = load_json("test.json") or {}
training = load_json("training.json") or {}
n_params = sum(p.numel() for p in model.parameters())
cfg = model.cfg
test_top1 = acc.get("test", {}).get("top1_accuracy")
LOGO = (ASSETS / "logo.svg").read_text() if (ASSETS / "logo.svg").exists() else "🪶"

# ---------------------------------------------------------------- hero
hero(LOGO, "Urdu-MiniGPT",
     'A tiny GPT that writes Urdu — trained from scratch. <span class="ur">اردو میں لکھیں</span>',
     [f"🧩 SentencePiece Unigram · {sp.get_piece_size():,} tokens",
      f"🧠 {n_params / 1e6:.1f}M parameters · no pretrained weights",
      f"📊 {test_top1:.1f}% next-token accuracy on test" if test_top1 else "📊 test results"])

tab_try, tab_tok, tab_res, tab_how = st.tabs(["🪶 Try it", "🔤 Tokenizer", "📊 Results", "⚙️ How it works"])

# ---------------------------------------------------------------- try it
EXAMPLES = {"🇵🇰 Pakistan": "پاکستان", "🏏 Cricket": "کرکٹ میچ میں", "🏛️ Government": "حکومت نے",
            "🌆 Lahore": "لاہور میں آج", "🎤 Prime Minister": "وزیر اعظم نے کہا کہ"}


def _pick_example():
    choice = st.session_state.get("ex_pick")
    if choice:
        st.session_state["prompt"] = EXAMPLES[choice]


def _clear():
    st.session_state["prompt"] = ""
    st.session_state["ex_pick"] = None
    st.session_state.pop("outputs", None)


with tab_try:
    st.markdown("Try an example")
    st.pills("examples", list(EXAMPLES), key="ex_pick", on_change=_pick_example, label_visibility="collapsed")
    prompt = st.text_area("prompt", key="prompt", height=120, label_visibility="collapsed",
                          placeholder="یہاں اردو کا ابتدائی جملہ لکھیں… (Type an Urdu opening, or leave empty)")
    b1, b2, b3 = st.columns([2.1, 1, 1.45])
    go = b1.button("🪶 Write Urdu text", type="primary", width="stretch")
    b2.button("Clear", width="stretch", on_click=_clear)
    with b3.popover("⚙️ Settings", width="stretch"):
        temperature = st.slider("Temperature", 0.1, 1.5, 0.7, 0.05, help="Lower = safer, higher = more creative.")
        top_k = st.slider("Top-k", 0, 200, 40, 5, help="Sample only from the k most likely tokens (0 = all).")
        rep_penalty = st.slider("Repetition penalty", 1.0, 2.0, 1.15, 0.05, help="Stops repeating loops.")
        max_new = st.slider("Max new tokens", 10, 300, 100, 10)
        n_samples = st.slider("Samples", 1, 4, 2)
        seed = st.number_input("Seed", 0, 99999, 42, help="Same seed + settings = same text.")

    if go:
        torch.manual_seed(int(seed))
        ids = [sp.eos_id()] + sp.encode(prompt.strip())  # training docs always start after </s>
        t0 = time.time()
        with st.spinner("Writing…"):
            outs = [generate(model, ids, max_new, temperature, top_k, rep_penalty, sp.eos_id())
                    for _ in range(n_samples)]
        st.session_state["outputs"] = dict(prompt=prompt.strip(), n_prompt=len(ids), outs=outs,
                                           ms=(time.time() - t0) * 1000)

    res = st.session_state.get("outputs")
    if res:
        new_tok = sum(len(o) - res["n_prompt"] for o in res["outs"])
        st.markdown(f'<div class="banner"><b>✅ Wrote {len(res["outs"])} sample'
                    f'{"s" if len(res["outs"]) > 1 else ""} · {new_tok} new tokens</b>'
                    f'<span>MiniGPT {n_params / 1e6:.1f}M · {DEVICE.upper()} · {res["ms"]:.0f} ms</span></div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for i, out in enumerate(res["outs"]):
            cont = html.escape(sp.decode(out[res["n_prompt"]:]))
            head = f'<span class="ptag">{html.escape(res["prompt"])}</span> ' if res["prompt"] else ""
            cols[i % 2].markdown(card(f"📝 Sample {i + 1}", f'<div class="urdu">{head}{cont}</div>'),
                                 unsafe_allow_html=True)
        if res["prompt"]:
            p_ids = sp.encode(res["prompt"])
            st.markdown(card("🔤 How your prompt was tokenized",
                             chips(sp.encode(res["prompt"], out_type=str), p_ids)), unsafe_allow_html=True)
    else:
        st.markdown('<p class="hint">Pick an example above, or type your own Urdu opening and press the button.</p>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- tokenizer
with tab_tok:
    text = st.text_area("tok", "کھلاڑیوں نے بہت محنت کی اور پاکستان نے میچ جیت لیا۔", height=100,
                        label_visibility="collapsed")
    if text.strip():
        pieces, ids = sp.encode(text, out_type=str), sp.encode(text)
        ok = sp.decode(ids) == text
        st.markdown(f'<div class="banner"><b>✅ Split into {len(ids)} tokens</b>'
                    f'<span>{len(text.split())} words · {len(text) / max(len(ids), 1):.2f} chars per token · '
                    f'round-trip {"exact" if ok else "changed"}</span></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.markdown(card("🔍 Pieces <small style='color:#64748b;font-weight:500'>(␣ = start of a word)</small>",
                         chips(pieces, ids)), unsafe_allow_html=True)
        c2.markdown(card("🔢 Token IDs fed to the model",
                         "".join(f'<span class="idpill">{t}</span>' for t in ids)), unsafe_allow_html=True)

# ---------------------------------------------------------------- results
with tab_res:
    if acc:
        t = acc["test"]
        st.markdown(f"""<div class="mgrid">
          <div class="mcard"><div class="k">Test loss</div><div class="v">{t['loss']:.3f}</div></div>
          <div class="mcard"><div class="k">Test perplexity</div><div class="v">{t['perplexity']:.1f}</div></div>
          <div class="mcard"><div class="k">Top-1 accuracy</div><div class="v">{t['top1_accuracy']:.1f}%</div>
               <div class="d">random guess = 0.05%</div></div>
          <div class="mcard"><div class="k">Top-5 accuracy</div><div class="v">{t['top5_accuracy']:.1f}%</div></div>
        </div>""", unsafe_allow_html=True)
        df = pd.DataFrame(acc).T.rename(columns={"tokens": "Tokens", "loss": "Loss", "perplexity": "Perplexity",
                                                 "top1_accuracy": "Top-1 %", "top5_accuracy": "Top-5 %"})
        df.index = df.index.str.capitalize()
        st.dataframe(df, width="stretch")
    if training.get("history"):
        st.markdown("##### Training curve")
        h = pd.DataFrame(training["history"]).set_index("step")
        h.columns = ["Train loss", "Val loss"]
        st.line_chart(h, height=300, color=["#2563eb", "#f97316"])
        st.caption(f"Best val loss {training['best_val_loss']:.4f} · trained in "
                   f"{training['training_minutes']} min on an RTX 5070 Ti")
    rows = []
    for f in ("sweep.json", "sweep2.json"):
        for name, r in (load_json(f) or {}).items():
            rows.append({"Run": name, "Layers": r["n_layer"], "Dim": r["n_embd"], "Dropout": r["dropout"],
                         "Ctx": r["block_size"], "LR": r["lr"], "Weight decay": r.get("wd", 0.1),
                         "Tied": r.get("tie", False), "Val loss": r["val_loss"], "Val top-1 %": r["val_top1"]})
    if rows:
        st.markdown("##### Settings we tried (picked on validation only)")
        st.dataframe(pd.DataFrame(rows).sort_values("Val top-1 %", ascending=False),
                     width="stretch", hide_index=True)

# ---------------------------------------------------------------- how it works
with tab_how:
    steps = [
        ("1 · Clean", "The course's ALIF Urdu Corpus split (train / val / test) is read as UTF-8 and cleaned."),
        ("2 · Tokenize", "A SentencePiece <b>Unigram</b> tokenizer with 2,000 tokens is learned from train.txt only."),
        ("3 · Train", f"A {cfg.n_layer}-layer, {cfg.n_embd}-dim decoder-only Transformer, written from scratch, "
                      "learns to predict the next token. Dropout, weight decay and early stopping on val."),
        ("4 · Write", "Starting from your prompt, it predicts one token at a time and samples with "
                      "temperature, top-k and a repetition penalty."),
    ]
    cols = st.columns(4)
    for c, (title, body) in zip(cols, steps):
        c.markdown(card(title, f'<div style="color:#475569;font-size:.95rem">{body}</div>'),
                   unsafe_allow_html=True)
    st.caption("Token-level perplexity depends on the tokenizer, so it should not be used alone to compare "
               "BPE and Unigram models.")

footer(f'Runs on {DEVICE.upper()} · checkpoint step {best_step} · '
       'your text is processed in memory and not stored')
