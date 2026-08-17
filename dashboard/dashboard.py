"""
Ali Analytics — Professional Customer Segmentation Dashboard (Database-backed)
Run with: streamlit run dashboard/dashboard.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from db import get_session, CustomerSegment

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Ali Analytics | Customer Segmentation",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------
# SVG Icon Library (monochrome white line icons)
# ------------------------------------------------------------------
SVG = {
    "users": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "diamond": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2.7 10.3a2.41 2.41 0 0 0 0 3.41l7.59 7.59a2.41 2.41 0 0 0 3.41 0l7.59-7.59a2.41 2.41 0 0 0 0-3.41L13.7 2.71a2.41 2.41 0 0 0-3.41 0z"/></svg>',
    "dollar": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "clock": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "chart": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "search": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "bulb": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>',
    "refresh": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>',
    "download": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "arrow": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>',
    "sparkle": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.5 5.5L19 10l-5.5 1.5L12 17l-1.5-5.5L5 10l5.5-1.5L12 3z"/><path d="M19 15l.5 2 2 .5-2 .5-.5 2-.5-2-2-.5 2-.5.5-2z"/></svg>',
    "target": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fafafa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
}

# ------------------------------------------------------------------
# Global styling / theme (black & white professional + animations)
# ------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"] * {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}

/* ---------------- App Background ---------------- */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1200px 800px at 90% -15%, rgba(65,105,225,0.10), transparent 50%),
        radial-gradient(900px 600px at -5% 20%, rgba(212,160,23,0.06), transparent 50%),
        radial-gradient(800px 500px at 50% 110%, rgba(5,150,105,0.05), transparent 50%),
        #09090b;
    background-attachment: fixed;
    animation: bgFadeIn 1s ease-out;
}
@keyframes bgFadeIn { from { opacity: 0; } to { opacity: 1; } }

[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }

/* ---------------- Hero Section ---------------- */
.dash-hero {
    margin-bottom: 8px;
    opacity: 0;
    animation: heroFadeIn 0.6s ease-out 0.2s forwards;
}
@keyframes heroFadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

.dash-title-wrap {
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 6px;
}
.dash-logo {
    width: 44px; height: 44px; border-radius: 12px;
    background: linear-gradient(135deg, #4169e1, #d4a017); color: #fff;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px; font-weight: 900; letter-spacing: -0.03em;
    box-shadow: 0 0 30px rgba(65,105,225,0.4);
    opacity: 0; animation: logoIn 0.5s cubic-bezier(.22,1,.36,1) 0.3s forwards;
}
@keyframes logoIn { from { opacity: 0; transform: scale(0.8) rotate(-8deg); } to { opacity: 1; transform: none; } }

.dash-title {
    font-size: 42px; font-weight: 900; letter-spacing: -0.03em; margin: 0;
    background: linear-gradient(90deg, #d4a017, #4169e1, #059669, #d4a017);
    background-size: 300% 100%;
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
    overflow: hidden; white-space: nowrap;
    border-right: 3px solid #d4a017;
    width: 0;
    animation: typewriter 1.2s steps(30) 0.4s forwards, blink 0.7s step-end 0.4s infinite, gradientShift 7s linear infinite;
}
@keyframes typewriter { from { width: 0; } to { width: 100%; } }
@keyframes blink { 0%, 100% { border-color: #d4a017; } 50% { border-color: transparent; } }
@keyframes gradientShift { 0% { background-position: 0% 50%; } 100% { background-position: 300% 50%; } }

.dash-sub {
    color: #a1a1aa; font-size: 15px; margin-top: 6px;
    opacity: 0; animation: subIn 0.6s ease-out 1.4s forwards;
}
.dash-sub b { color: #d4d4d8; }
@keyframes subIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

.dash-desc {
    color: #71717a; font-size: 13px; margin-top: 2px;
    opacity: 0; animation: subIn 0.6s ease-out 1.6s forwards;
}

.live-badge {
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
    color: #d4a017; background: rgba(212,160,23,0.08);
    border: 1px solid rgba(212,160,23,0.30);
    padding: 4px 14px; border-radius: 999px;
    opacity: 0; animation: badgeIn 0.5s ease-out 1.8s forwards;
}
@keyframes badgeIn { from { opacity: 0; transform: translateX(20px); } to { opacity: 1; transform: none; } }
.pulse-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #d4a017; animation: pulseDot 1.4s ease-in-out infinite;
}
@keyframes pulseDot { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: .4; transform: scale(.7); } }

.hero-line {
    height: 1px; margin-top: 18px; border: none;
    background: linear-gradient(90deg, transparent, rgba(212,160,23,0.5), rgba(65,105,225,0.5), transparent);
    opacity: 0; animation: lineIn 0.8s ease-out 2s forwards;
}
@keyframes lineIn { from { opacity: 0; transform: scaleX(0); } to { opacity: 1; transform: scaleX(1); } }

/* ---------------- Sections ---------------- */
.dash-section-title {
    display: flex; align-items: center; gap: 10px;
    font-size: 18px; font-weight: 700; color: #fafafa; margin: 12px 0 14px;
}
.dash-section-title .bar {
    width: 4px; height: 18px; border-radius: 4px;
    background: linear-gradient(180deg, #4169e1, #d4a017);
    box-shadow: 0 0 12px rgba(65,105,225,0.6);
}

.dash-hr {
    border: none; height: 1px; margin: 20px 0;
    background: linear-gradient(90deg, transparent, rgba(65,105,225,0.35), rgba(212,160,23,0.35), transparent);
}

/* ---------------- Tabs ---------------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 6px; background: rgba(255,255,255,0.03);
    padding: 6px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stTabs"] button[data-baseweb="tab"] {
    background: transparent; border: none; border-radius: 10px;
    color: #71717a; font-weight: 600; padding: 8px 20px;
    transition: all .25s ease;
}
[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    color: #d4d4d8; background: rgba(255,255,255,0.04);
}
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #4169e1, #1e40af); color: #fff;
    box-shadow: 0 4px 20px rgba(65,105,225,0.35);
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none; }

/* ---------------- Buttons ---------------- */
.stButton > button {
    background: linear-gradient(135deg, #4169e1, #1e40af); color: #fff; border: none;
    border-radius: 10px; font-weight: 700; padding: .5rem 1.3rem;
    box-shadow: 0 4px 16px rgba(65,105,225,0.35);
    transition: all .2s ease;
    letter-spacing: 0.01em;
}
.stButton > button:hover {
    transform: translateY(-2px); color: #fff;
    box-shadow: 0 8px 28px rgba(65,105,225,0.5);
}
.stButton > button:active { transform: translateY(0); }

.stDownloadButton > button {
    background: transparent; color: #d4a017;
    border: 1px solid rgba(212,160,23,0.35);
    border-radius: 10px; font-weight: 700; padding: .5rem 1.3rem;
    box-shadow: none;
    transition: all .2s ease;
}
.stDownloadButton > button:hover {
    background: rgba(212,160,23,0.1); color: #d4a017;
    border-color: rgba(212,160,23,0.6);
    box-shadow: none;
}

/* ---------------- Dataframe / expander ---------------- */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; overflow: hidden;
}
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
}

/* ---------------- Inputs — BLACK TEXT FOR NUMBER INPUTS ---------------- */
[data-testid="stNumberInput"] [data-baseweb="input"] {
    background: #ffffff !important;
    border-radius: 10px !important;
    border: 1px solid rgba(0,0,0,0.2) !important;
    color: #000000 !important;
}
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] input[type="text"],
[data-testid="stNumberInput"] input[type="number"],
[data-testid="stNumberInput"] input:not([type]) {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #000000 !important;
    opacity: 1 !important;
    font-size: 16px !important;
}
[data-testid="stNumberInput"] input::placeholder {
    color: #888888 !important;
    -webkit-text-fill-color: #888888 !important;
}
[data-testid="stNumberInput"]:focus-within [data-baseweb="input"],
[data-testid="stNumberInput"] input:focus {
    border-color: rgba(65,105,225,0.6) !important;
    box-shadow: 0 0 0 2px rgba(65,105,225,0.2) !important;
    outline: none !important;
}
[data-testid="stNumberInput"] [data-baseweb="button-group"] button {
    background: #f0f0f0 !important;
    color: #333333 !important;
    border: 1px solid rgba(0,0,0,0.15) !important;
}
[data-testid="stNumberInput"] [data-baseweb="button-group"] button:hover {
    background: #e0e0e0 !important;
    color: #000000 !important;
}
[data-testid="stNumberInput"] [data-baseweb="button-group"] svg {
    fill: #333333 !important;
}

[data-testid="stTextInput"] input {
    background: #ffffff !important;
    border-radius: 10px !important;
    color: #000000 !important;
    border: 1px solid rgba(0,0,0,0.2) !important;
    -webkit-text-fill-color: #000000 !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: rgba(65,105,225,0.6) !important;
    box-shadow: 0 0 0 2px rgba(65,105,225,0.2) !important;
}

[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.05) !important;
    border-radius: 10px !important;
    color: #fafafa !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
}

/* Force number input value text to be BLACK */
[data-testid="stNumberInput"] div[data-baseweb="input"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}
[data-testid="stNumberInput"] div[data-baseweb="input"] {
    color: #000000 !important;
    background: #ffffff !important;
}
/* Also fix text input - BLACK TEXT */
[data-testid="stTextInput"] [data-baseweb="input"] {
    background: #ffffff !important;
    color: #000000 !important;
    border: 1px solid rgba(0,0,0,0.2) !important;
}
[data-testid="stTextInput"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}
[data-testid="stTextInput"] input::placeholder {
    color: #888888 !important;
    -webkit-text-fill-color: #888888 !important;
}
[data-testid="stTextInput"] div[data-baseweb="input"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}
[data-testid="stTextInput"] div[data-baseweb="input"] {
    background: #ffffff !important;
}
/* Fix selectbox */
[data-testid="stSelectbox"] div[data-baseweb="select"] div {
    color: #000000 !important;
}

.stAlert { border-radius: 12px; }
.stCaption, [data-testid="stCaption"] { color: #71717a !important; }

/* ---------------- Insight chips ---------------- */
.insight-chip-wrap { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 10px 0 6px; }
@media (max-width: 900px) { .insight-chip-wrap { grid-template-columns: 1fr; } }
.insight-chip-box {
    padding: 18px 20px; border-radius: 14px;
    background: #18181b; border: 1px solid rgba(255,255,255,0.06);
    border-top: 3px solid var(--chip-color, #4169e1);
}
.insight-chip-box:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(0,0,0,0.4);
}
.insight-chip-box .chip-label {
    font-size: 11px; font-weight: 700; letter-spacing: .08em;
    text-transform: uppercase; color: #71717a;
}
.insight-chip-box .chip-value {
    font-size: 20px; font-weight: 800; color: #fafafa; margin: 6px 0 2px;
}
.insight-chip-box .chip-sub { font-size: 12.5px; color: #71717a; margin-top: 2px; }

/* ---------------- Prediction card ---------------- */
.pred-card {
    margin-top: 10px; padding: 30px 34px; border-radius: 18px; text-align: center;
    background: linear-gradient(135deg, rgba(65,105,225,0.08), rgba(212,160,23,0.06));
    border: 1px solid rgba(212,160,23,0.30);
    box-shadow: 0 20px 60px -20px rgba(0,0,0,0.7);
}
.pred-card .pred-label {
    font-size: 11px; font-weight: 700; letter-spacing: .12em;
    text-transform: uppercase; color: #d4a017;
}
.pred-card .pred-value {
    font-size: 36px; font-weight: 900; color: #fafafa; margin: 10px 0 4px;
    letter-spacing: -0.02em;
}
.pred-card .pred-sub { font-size: 13px; color: #71717a; }

/* ---------------- Footer ---------------- */
.footer { color: #52525b; font-size: 12px; text-align: center; margin-top: 30px; }
.footer b { color: #d4a017; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def section_title(text, icon_svg=""):
    icon_html = f'<span style="display:flex;align-items:center;">{icon_svg}</span>' if icon_svg else '<span class="bar"></span>'
    st.markdown(
        f'<div class="dash-section-title">{icon_html}{text}</div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Animated KPI cards (self-contained HTML + CSS + count-up JS)
# ------------------------------------------------------------------
CARD_TMPL = """
<div class="kpi-card" style="--delay:@@DELAY@@s;">
  <div class="kpi-icon" style="background:rgba(@@R@@,@@G@@,@@B@@,0.12); border-color:rgba(@@R@@,@@G@@,@@B@@,0.3);">@@ICON@@</div>
  <div class="kpi-body">
    <div class="kpi-label">@@LABEL@@</div>
    <div class="kpi-value" data-target="@@TARGET@@" data-decimals="@@DEC@@"
         data-prefix="@@PREFIX@@" data-suffix="@@SUFFIX@@">0</div>
    <div class="kpi-sub">@@SUB@@</div>
  </div>
</div>
"""

KPI_WRAP_TMPL = """
<style>
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 10px 0 14px; }
@media (max-width: 900px) { .kpi-grid { grid-template-columns: 1fr 1fr; } }
.kpi-card {
    position: relative; overflow: hidden; display: flex; align-items: center; gap: 14px;
    padding: 20px; border-radius: 16px;
    background: #18181b; border: 1px solid rgba(255,255,255,0.06);
    opacity: 0; animation: kpiIn .6s cubic-bezier(.22,1,.36,1) forwards;
    animation-delay: var(--delay);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(255,255,255,0.18);
    box-shadow: 0 12px 40px -12px rgba(0,0,0,0.6);
}
@keyframes kpiIn { from { opacity: 0; transform: translateY(24px) scale(.97); } to { opacity: 1; transform: none; } }
.kpi-icon {
    width: 48px; height: 48px; border-radius: 13px;
    display: grid; place-items: center;
    border: 1px solid transparent;
    flex-shrink: 0;
}
.kpi-body { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.kpi-label { color: #71717a; font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
.kpi-value {
    font-size: 28px; font-weight: 800; color: #fafafa;
    letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
}
.kpi-sub { color: #52525b; font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
</style>
<div class="kpi-grid">@@CARDS@@</div>
<script>
(function () {
    function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }
    function animate(el) {
        var target = parseFloat(el.dataset.target);
        var dec = parseInt(el.dataset.decimals || '0', 10);
        var prefix = el.dataset.prefix || '';
        var suffix = el.dataset.suffix || '';
        var dur = 1400, start = null;
        function tick(now) {
            if (!start) start = now;
            var p = Math.min((now - start) / dur, 1);
            var val = target * easeOutCubic(p);
            el.textContent = prefix + val.toLocaleString('en-US', {
                minimumFractionDigits: dec, maximumFractionDigits: dec }) + suffix;
            if (p < 1) requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
    }
    document.querySelectorAll('.kpi-value').forEach(function (el) {
        if (el.dataset.done) return;
        el.dataset.done = '1';
        animate(el);
    });
})();
</script>
"""


def kpi_cards_html(cards):
    cards_html = ""
    for c in cards:
        h = c.get("color", "#818cf8").lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        cards_html += (
            CARD_TMPL
            .replace("@@DELAY@@", c["delay"])
            .replace("@@ICON@@", c["icon"])
            .replace("@@LABEL@@", c["label"])
            .replace("@@TARGET@@", str(c["value"]))
            .replace("@@DEC@@", str(c.get("decimals", 0)))
            .replace("@@PREFIX@@", c.get("prefix", ""))
            .replace("@@SUFFIX@@", c.get("suffix", ""))
            .replace("@@SUB@@", c.get("sub", ""))
            .replace("@@R@@", str(r))
            .replace("@@G@@", str(g))
            .replace("@@B@@", str(b))
        )
    return KPI_WRAP_TMPL.replace("@@CARDS@@", cards_html)


# ------------------------------------------------------------------
# Load model, scaler, and segmented data FROM THE DATABASE
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    scaler = joblib.load(os.path.join(BASE, "src", "scaler.pkl"))
    model = joblib.load(os.path.join(BASE, "src", "model.pkl"))
    return scaler, model


@st.cache_data(ttl=60)
def load_data():
    from sqlalchemy import text
    session = get_session()
    result = session.execute(
        text("SELECT customer_id, recency_days, frequency, monetary, segment, segment_label FROM customer_segments")
    )
    df = pd.DataFrame(result.fetchall(), columns=["customer_id", "recency_days", "frequency", "monetary", "segment", "segment_label"])
    session.close()
    return df


with st.spinner("Loading model and data..."):
    scaler, model = load_model()
    df = load_data()

if df.empty:
    st.warning("No segment data found in the database yet. Run `python src/train.py` first.")
    st.stop()

SEGMENT_LABELS = dict(zip(df["segment"], df["segment_label"]))
seg_labels_sorted = df.sort_values("segment")["segment_label"].unique()

# Royal color palette
MONO_PALETTE = ["#4169e1", "#d4a017", "#059669", "#dc143c", "#7b2d8e", "#0f52ba"]
SEG_COLORS = {label: MONO_PALETTE[i % len(MONO_PALETTE)] for i, label in enumerate(seg_labels_sorted)}

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": "#a1a1aa"},
        "colorway": MONO_PALETTE,
        "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
        "xaxis": {"gridcolor": "rgba(255,255,255,0.05)", "zerolinecolor": "rgba(255,255,255,0.1)"},
        "yaxis": {"gridcolor": "rgba(255,255,255,0.05)", "zerolinecolor": "rgba(255,255,255,0.1)"},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "y": -0.2},
        "hoverlabel": {"bgcolor": "#18181b", "font": {"color": "#fafafa", "size": 13}, "bordercolor": "#4169e1"},
    }
}

# ------------------------------------------------------------------
# Derived summaries
# ------------------------------------------------------------------
profile = df.groupby("segment_label")[["recency_days", "frequency", "monetary"]].mean().round(1)
profile["customers"] = df["segment_label"].value_counts()
profile["share_%"] = (profile["customers"] / len(df) * 100).round(1)
profile = profile.reindex(columns=["customers", "share_%", "recency_days", "frequency", "monetary"])

top_seg = profile["monetary"].idxmax()
largest_seg = profile["customers"].idxmax()
risk_seg = profile["recency_days"].idxmax()
hv_count = int(df["segment_label"].str.contains("High", case=False, na=False).sum())

# ------------------------------------------------------------------
# Header — Hero Section with typewriter animation
# ------------------------------------------------------------------
h1, h2 = st.columns([6, 1])
with h1:
    st.markdown(
        f"""
        <div class="dash-hero">
          <div style="margin-bottom:10px;">
            <span class="live-badge"><span class="pulse-dot"></span>Live &nbsp;&middot;&nbsp; Database-backed</span>
          </div>
          <div class="dash-title-wrap">
            <div class="dash-logo">A</div>
            <div class="dash-title">Ali Analytics</div>
          </div>
          <div class="dash-sub">Customer Intelligence Platform</div>
          <div class="dash-desc">Recency &middot; Frequency &middot; Monetary segmentation powered by machine learning</div>
        </div>
        <hr class="hero-line">
        """,
        unsafe_allow_html=True,
    )
with h2:
    st.write("")
    st.write("")
    if st.button("↻ Refresh", help="Reload data from the database"):
        load_data.clear()
        st.rerun()

# ------------------------------------------------------------------
# Animated KPI cards
# ------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Total Customers", f"{len(df):,}", help="unique shoppers in cohort")
with k2:
    st.metric("High-Value Customers", f"{hv_count:,}", help=f"{top_seg} segment")
with k3:
    st.metric("Avg. Spend / Customer", f"${df['monetary'].mean():,.0f}", help="lifetime value per customer")
with k4:
    st.metric("Avg. Recency", f"{df['recency_days'].mean():.0f} days", help="days since last order")

st.markdown('<hr class="dash-hr">', unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab_overview, tab_explorer, tab_predict = st.tabs([
    "Overview",
    "Customer Explorer",
    "Segment Predictor",
])

# ==================================================================
# TAB 1 — OVERVIEW
# ==================================================================
with tab_overview:
    section_title("Segment Insights", SVG["chart"])
    seg_counts = df["segment_label"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Customers"]

    c_left, c_right = st.columns([1, 1.1])
    with c_left:
        fig_pie = px.pie(
            seg_counts, names="Segment", values="Customers", hole=0.55,
            color="Segment", color_discrete_map=SEG_COLORS,
        )
        fig_pie.update_traces(
            textposition="inside", textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>%{value} customers (%{percent})<extra></extra>",
            marker=dict(line=dict(color="#09090b", width=2)),
            pull=[0.03 if i == 0 else 0 for i in range(len(seg_counts))],
        )
        fig_pie.update_layout(template=PLOTLY_TEMPLATE, title="Segment Sizes", showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_right:
        prow = profile.reset_index()
        metrics = ["recency_days", "frequency", "monetary"]
        melt = prow.melt(id_vars="segment_label", value_vars=metrics, var_name="metric", value_name="value")
        for m in metrics:
            maxv = melt.loc[melt["metric"] == m, "value"].max()
            melt.loc[melt["metric"] == m, "scaled"] = melt.loc[melt["metric"] == m, "value"] / maxv
        fig_bar = px.bar(
            melt, x="segment_label", y="scaled", color="metric", barmode="group",
            custom_data=["value"],
            color_discrete_map={
                "recency_days": "#dc143c", "frequency": "#4169e1", "monetary": "#059669",
            },
            labels={"scaled": "Share of max", "segment_label": ""},
        )
        fig_bar.update_traces(
            hovertemplate="%{x} &middot; %{y:.0%} of max<br><b>%{customdata[0]:,.1f}</b><extra></extra>",
            marker_line_width=0,
        )
        fig_bar.update_layout(
            template=PLOTLY_TEMPLATE,
            title="Segment Profiles (normalized to max per metric)",
            yaxis_tickformat=".0%",
            legend_title_text="",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown('<hr class="dash-hr">', unsafe_allow_html=True)

    section_title("Segment Profile Table")
    st.dataframe(
        profile,
        use_container_width=True,
        column_config={
            "customers": st.column_config.NumberColumn("Customers", format="%d"),
            "share_%": st.column_config.ProgressColumn(
                "Share of Total", min_value=0, max_value=100.0, format="%.1f%%"
            ),
            "recency_days": st.column_config.NumberColumn("Avg Recency (days)", format="%.1f"),
            "frequency": st.column_config.NumberColumn("Avg Frequency (orders)", format="%.1f"),
            "monetary": st.column_config.BarChartColumn("Avg Monetary ($)"),
        },
    )

    st.markdown('<hr class="dash-hr">', unsafe_allow_html=True)

    section_title("Customer Distribution")
    fig_scatter = px.scatter(
        df, x="frequency", y="monetary", color="segment_label",
        color_discrete_map=SEG_COLORS,
        size="monetary", size_max=28,
        hover_data=["customer_id", "recency_days"],
        labels={"frequency": "Frequency (orders)", "monetary": "Monetary ($)", "segment_label": ""},
    )
    fig_scatter.update_traces(
        opacity=0.8,
        marker=dict(line=dict(width=0.5, color="#09090b")),
    )
    fig_scatter.update_layout(template=PLOTLY_TEMPLATE, title="Spend vs. Order Frequency by Segment")
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown('<hr class="dash-hr">', unsafe_allow_html=True)

    section_title("Key Takeaways")
    chips = [
        {
            "t": "Highest spenders", "color": "#059669",
            "v": f"{top_seg}",
            "s": f"${profile.loc[top_seg, 'monetary']:,.0f} avg. lifetime value",
        },
        {
            "t": "Largest cohort", "color": "#4169e1",
            "v": f"{largest_seg}",
            "s": f"{int(profile.loc[largest_seg, 'customers'])} customers ({profile.loc[largest_seg, 'share_%']:.0f}% of base)",
        },
        {
            "t": "Most at risk", "color": "#dc143c",
            "v": f"{risk_seg}",
            "s": f"{profile.loc[risk_seg, 'recency_days']:.0f} days avg. since last order",
        },
    ]
    ic1, ic2, ic3 = st.columns(3)
    for col, c in zip([ic1, ic2, ic3], chips):
        with col:
            st.markdown(
                f"""<div class="insight-chip-box" style="--chip-color:{c['color']};">
                    <div class="chip-label">{c['t']}</div>
                    <div class="chip-value">{c['v']}</div>
                    <div class="chip-sub">{c['s']}</div>
                </div>""",
                unsafe_allow_html=True,
            )

# ==================================================================
# TAB 2 — CUSTOMER EXPLORER
# ==================================================================
with tab_explorer:
    section_title("Filters", SVG["search"])
    f1, f2, f3 = st.columns([1.6, 1.6, 1])
    with f1:
        segment_filter = st.multiselect(
            "Segment", options=list(seg_labels_sorted), default=list(seg_labels_sorted)
        )
    with f2:
        search = st.text_input("Search Customer ID", placeholder="e.g. 1001")
    with f3:
        sort_by = st.selectbox("Sort by", ["monetary", "frequency", "recency_days", "customer_id"])

    filtered = df[df["segment_label"].isin(segment_filter)]
    if search:
        filtered = filtered[filtered["customer_id"].astype(str).str.contains(search, case=False)]
    filtered = filtered.sort_values(sort_by, ascending=False)

    section_title("Customer Table")
    st.dataframe(
        filtered[["customer_id", "segment_label", "recency_days", "frequency", "monetary"]],
        use_container_width=True,
        height=430,
        hide_index=True,
        column_config={
            "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
            "segment_label": "Segment",
            "recency_days": st.column_config.NumberColumn("Recency (days)", format="%d"),
            "frequency": st.column_config.NumberColumn("Frequency", format="%d"),
            "monetary": st.column_config.ProgressColumn(
                "Monetary ($)", min_value=0, max_value=float(df["monetary"].max()), format="$%d"
            ),
        },
    )
    st.caption(f"Showing {len(filtered):,} of {len(df):,} customers")

    dl1, dl2 = st.columns([1, 5])
    with dl1:
        st.download_button(
            "Export CSV",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="customers_filtered.csv",
            mime="text/csv",
        )

    st.markdown('<hr class="dash-hr">', unsafe_allow_html=True)

    section_title("Top 10 Customers by Spend")
    top10 = df.nlargest(10, "monetary")
    st.dataframe(
        top10[["customer_id", "segment_label", "recency_days", "frequency", "monetary"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
            "segment_label": "Segment",
            "monetary": st.column_config.BarChartColumn("Monetary ($)", y_min=0, y_max=float(df["monetary"].max())),
        },
    )

# ==================================================================
# TAB 3 — SEGMENT PREDICTOR
# ==================================================================
with tab_predict:
    section_title("Predict a New Customer's Segment", SVG["target"])
    p1, p2, p3 = st.columns(3)
    with p1:
        recency = st.number_input("Recency (days since last order)", min_value=0, value=30)
    with p2:
        frequency = st.number_input("Frequency (number of orders)", min_value=0, value=10)
    with p3:
        monetary = st.number_input("Monetary (total spend $)", min_value=0.0, value=500.0)

    predict_clicked = st.button("Predict Segment", type="primary")

    if predict_clicked:
        input_features = np.array([[recency, frequency, monetary]])
        scaled_input = scaler.transform(input_features)
        pred_segment = int(model.predict(scaled_input)[0])
        pred_label = SEGMENT_LABELS.get(pred_segment, "Unknown")

        st.markdown(
            f"""
            <div class="pred-card">
              <div class="pred-label">Predicted Segment</div>
              <div class="pred-value">{pred_segment} &middot; {pred_label}</div>
              <div class="pred-sub">Recency {recency:,.0f} d &middot; Frequency {frequency:,.0f} &middot; Spend ${monetary:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        norm = df.groupby("segment_label")[["recency_days", "frequency", "monetary"]].mean()
        mins, maxs = norm.min(), norm.max()
        norm_scaled = (norm - mins) / (maxs - mins + 1e-9)
        input_scaled = (np.array([recency, frequency, monetary]) - mins.values) / (maxs.values - mins.values + 1e-9)

        fig_radar = go.Figure()
        for label in norm_scaled.index:
            fig_radar.add_trace(go.Scatterpolar(
                r=norm_scaled.loc[label].tolist(),
                theta=["Recency", "Frequency", "Monetary"],
                fill="toself",
                name=label,
                line=dict(color=SEG_COLORS[label], width=2),
                opacity=0.4,
            ))
        fig_radar.add_trace(go.Scatterpolar(
            r=input_scaled.tolist(),
            theta=["Recency", "Frequency", "Monetary"],
            name="This customer",
            line=dict(color="#d4a017", width=3, dash="dash"),
            opacity=1,
        ))
        fig_radar.update_layout(
            template=PLOTLY_TEMPLATE,
            title="Where This Customer Sits vs. Segment Profiles",
            legend_title_text="",
            polar=dict(
                bgcolor="rgba(255,255,255,0.01)",
                radialaxis=dict(visible=True, range=[0, 1], tickvals=[0, 0.5, 1]),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            ),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
st.markdown(
    f"""<div class="footer">
        <b>Ali Analytics</b> &middot; K-Means (RFM) &middot; last refreshed {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} &middot; model + scaler from <code>src/</code>
    </div>""",
    unsafe_allow_html=True,
)
