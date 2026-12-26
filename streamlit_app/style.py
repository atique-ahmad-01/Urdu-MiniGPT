"""Shared look for every page: the CSS and small HTML helpers."""
import html

import streamlit as st

CSS = """
<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&family=Source+Sans+3:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
:root { --indigo:#4338ca; --indigo-soft:#eef2ff; --line:#e2e8f0; --muted:#64748b; --ink:#0f172a; }
html, body, [class*="css"], .stMarkdown, button, textarea { font-family:'Source Sans 3', sans-serif; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none; }
.block-container { max-width:1080px; padding-top:3.2rem; padding-bottom:3rem; }
/* hero */
.hero { text-align:center; padding:1.9rem 1.5rem 1.6rem; border-radius:22px; border:1px solid #dbe3f4;
        background:linear-gradient(180deg,#e3e9fb 0%,#f1f3fd 55%,#fafbff 100%); margin-bottom:1.4rem; }
.hero .logo { font-size:2.6rem; line-height:1; }
.hero .logo svg { width:52px; height:58px; display:inline-block; }
.hero h1 { margin:.35rem 0 .15rem; font-size:2.35rem; font-weight:800; color:var(--indigo); letter-spacing:-.01em; padding:0; }
.hero .sub { color:#475569; font-size:1.08rem; margin-bottom:1rem; }
.hero .sub .ur { font-family:'Noto Nastaliq Urdu',serif; }
.pill { display:inline-block; background:#fff; border:1px solid #dbe3f4; border-radius:999px;
        padding:.3rem .8rem; margin:.15rem .2rem; font-size:.86rem; font-weight:700; color:#1e293b; }
/* tabs */
.stTabs [data-baseweb="tab-list"] { gap:1.4rem; border-bottom:2px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:.4rem 0; font-weight:600; }
/* inputs */
textarea { direction:rtl; font-family:'Noto Nastaliq Urdu',serif !important; font-size:1.2rem !important;
           line-height:2.2 !important; background:#f8fafc !important; border-radius:12px !important; }
.stButton > button, [data-testid="stPopover"] button { border-radius:10px; height:2.75rem; font-weight:600; }
.stButton > button[kind="primary"] { background:#2563eb; border-color:#2563eb; }
.hint { color:var(--muted); font-size:.92rem; margin:.4rem 0 0; }
/* result banner + cards */
.banner { display:flex; justify-content:space-between; align-items:center; margin:1.3rem 0 1rem;
          padding:.85rem 1.1rem; border-radius:12px; background:#ecfdf5; border:1px solid #a7f3d0; }
.banner b { color:#047857; font-size:1.05rem; }
.banner span { color:#059669; font-size:.85rem; font-weight:600; }
.rcard { border:1px solid var(--line); border-radius:14px; padding:1rem 1.15rem 1.1rem; background:#fff;
         height:100%; margin-bottom:1rem; }
.rcard h4 { margin:0 0 .5rem; font-size:1rem; font-weight:700; color:var(--ink); padding:0; }
.urdu { font-family:'Noto Nastaliq Urdu',serif; direction:rtl; text-align:right; font-size:1.25rem;
        line-height:2.7; color:var(--ink); }
.ptag { display:inline-block; background:#2563eb; color:#fff; border-radius:7px; padding:0 .5rem; margin-left:.25rem; }
/* token chips (piece + small-caps id, like entity tags) */
.chips { direction:rtl; text-align:right; line-height:3; }
.tok { display:inline-flex; align-items:baseline; gap:.3rem; margin:.12rem; padding:.05rem .5rem;
       border-radius:8px; border:1.5px solid; font-family:'Noto Nastaliq Urdu',serif; font-size:1.15rem; }
.tok small { font-family:'Source Sans 3',sans-serif; font-size:.62rem; font-weight:700; letter-spacing:.04em; }
.c0{border-color:#14b8a6;background:#f0fdfa;color:#0f766e}.c1{border-color:#f97316;background:#fff7ed;color:#c2410c}
.c2{border-color:#3b82f6;background:#eff6ff;color:#1d4ed8}.c3{border-color:#a855f7;background:#faf5ff;color:#7e22ce}
.c4{border-color:#ec4899;background:#fdf2f8;color:#be185d}
.idpill { display:inline-block; margin:.15rem; padding:.1rem .55rem; border-radius:7px; color:#fff;
          font-weight:700; font-size:.85rem; background:#475569; }
/* metrics */
.mgrid { display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; margin:.4rem 0 1rem; }
.mcard { border:1px solid var(--line); border-radius:14px; padding:.85rem 1rem; background:#fff; }
.mcard .k { color:var(--muted); font-size:.82rem; font-weight:600; }
.mcard .v { color:var(--ink); font-size:1.55rem; font-weight:800; }
.mcard .d { color:#059669; font-size:.8rem; font-weight:700; }
@media (max-width:700px){ .mgrid{grid-template-columns:repeat(2,1fr);} .banner{flex-direction:column;gap:.2rem;} }
.footer { text-align:center; color:var(--muted); font-size:.85rem; margin-top:2.6rem; }
.new { background:#dbeafe; color:#1d4ed8; border-radius:6px; padding:0 .2rem; }
.mask { display:inline-block; background:#e2e8f0; color:#64748b; border-radius:6px; padding:0 .35rem;
        font-family:'Source Sans 3',sans-serif; font-size:.7rem; font-weight:700; line-height:1.6; }
.choice { border:1px solid #dbe3f4; border-radius:20px; padding:1.5rem 1.5rem 1.2rem; background:#fff;
          min-height:430px; margin-bottom:.8rem; }
.choice .icon { font-size:2.2rem; line-height:1; }
.choice h3 { margin:.5rem 0 .1rem; font-size:1.5rem; font-weight:800; color:var(--indigo); padding:0; }
.choice .tag { color:var(--muted); font-size:.85rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; }
.choice p { color:#334155; font-size:1rem; margin:.6rem 0 .8rem; }
.choice ul { margin:0 0 .4rem 1.1rem; padding:0; color:#475569; font-size:.95rem; }
.flow { direction:rtl; white-space:nowrap; overflow:hidden; text-align:right; font-family:'Noto Nastaliq Urdu',serif; font-size:1.05rem; line-height:2.4;
        background:#f8fafc; border-radius:12px; padding:.2rem .8rem; margin:.4rem 0 .5rem; }
.flow .arrow { font-family:'Source Sans 3',sans-serif; color:var(--muted); font-size:.8rem; }
.stepinfo { color:var(--muted); font-size:.9rem; font-weight:600; margin-bottom:.3rem; }
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(logo, title, sub, pills):
    pills_html = "".join(f'<span class="pill">{p}</span>' for p in pills)
    st.markdown(f'<div class="hero"><div class="logo">{logo}</div><h1>{title}</h1>'
                f'<div class="sub">{sub}</div>{pills_html}</div>', unsafe_allow_html=True)


def card(title, body):
    return f'<div class="rcard"><h4>{title}</h4>{body}</div>'


def banner(left, right):
    st.markdown(f'<div class="banner"><b>{left}</b><span>{right}</span></div>', unsafe_allow_html=True)


def chips(pieces, ids):
    """Token pieces with their IDs, like entity tags."""
    out = "".join(f'<span class="tok c{i % 5}">{html.escape(p.replace("▁", "␣"))}<small>{t}</small></span>'
                  for i, (p, t) in enumerate(zip(pieces, ids)))
    return f'<div class="chips">{out}</div>'


def footer(text):
    st.markdown(f'<div class="footer">{text}</div>', unsafe_allow_html=True)
