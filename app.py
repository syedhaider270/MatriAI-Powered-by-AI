"""
app.py - MatriAI UI & coordination layer.
Responsive, Streamlit-deployable inventory, BOM, traceability, RAG Q&A,
and workflow dashboard.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import workflow as wf

st.set_page_config(
    page_title="MatriAI · Inventory Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

STATE_DIR = Path(".matriai_state")
STATE_FILE = STATE_DIR / "workspace_state.json"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg-canvas: #eef4f1;
  --card-bg: #ffffff;
  --card-border: #a7e3c0;
  --brand-green: #22c55e;
  --brand-teal: #06b6d4;
  --brand-navy: #1d4ed8;
  --brand-purple: #c084fc;
  --brand-amber: #fbbf24;
  --ink: #1e293b;
  --muted: #64748b;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
}

.stApp {
  background: radial-gradient(circle at 12% 10%, #e0f2fe 0%, #eef4f1 45%, #dcfce7 100%);
}

.block-container {
  padding-top: 0.7rem !important;
  padding-bottom: 3.6rem !important;
  padding-left: clamp(0.65rem, 1.4vw, 1.35rem) !important;
  padding-right: clamp(0.65rem, 1.4vw, 1.35rem) !important;
  max-width: 100% !important;
}

.inv-banner {
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 48%, #22c55e 100%);
  border-radius: 14px;
  padding: 11px 18px;
  color: #ffffff;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
}
.inv-banner-left { display: flex; align-items: center; gap: 12px; min-width: 240px; }
.inv-banner h1 { margin: 0; font-size: clamp(1.05rem, 1.6vw, 1.3rem); font-weight: 800; color: #ffffff; }
.inv-banner p { margin: 2px 0 0; font-size: 0.72rem; color: rgba(255,255,255,0.92); text-transform: uppercase; }
.inv-banner-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.inv-chip {
  background: rgba(255,255,255,0.18);
  border: 1px solid rgba(255,255,255,0.32);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #ffffff;
  white-space: nowrap;
}

.accent-kpi {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  display: flex;
  align-items: stretch;
  overflow: hidden;
  min-height: 170px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
}
.accent-kpi-icon {
  width: 54px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.4rem;
  color: #ffffff;
  background: linear-gradient(180deg, #22c55e 0%, #16a34a 100%);
  flex-shrink: 0;
}
.accent-kpi.cyan .accent-kpi-icon { background: linear-gradient(180deg, #06b6d4 0%, #0284c7 100%); }
.accent-kpi-body { padding: 12px 14px; display: flex; flex-direction: column; justify-content: center; min-width: 0; }
.accent-kpi-lbl { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
.accent-kpi-val { font-size: clamp(1.15rem, 1.5vw, 1.48rem); font-weight: 800; line-height: 1.15; color: #22c55e; word-break: break-word; }
.accent-kpi.cyan .accent-kpi-val { color: #0284c7; }
.accent-kpi-sub { font-size: 0.73rem; color: var(--muted); margin-top: 4px; }

.gauge-wrap {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  padding: 8px 10px 6px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
}
.gauge-val {
  text-align: center;
  font-size: 1.35rem;
  font-weight: 800;
  color: #1e293b;
  margin-top: -26px;
  line-height: 1.1;
}

.viz-card {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 14px;
  padding: 10px 12px 8px;
  box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
  margin-bottom: 8px;
}
.viz-title { font-size: 0.95rem; font-weight: 700; color: var(--ink); margin: 0 0 2px; }
.viz-note { font-size: 0.72rem; color: var(--muted); margin-bottom: 4px; }

.ops-strip {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  padding: 10px 14px;
  margin-top: 6px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
}
.ops-pill {
  background: #f1f5f9;
  border: 1px solid #cbd5e1;
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.75rem;
  font-weight: 600;
  color: #0f172a;
}

.ask-panel {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 14px;
  padding: 10px 14px;
  margin-top: 10px;
  box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
}
.ask-panel-hdr { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
.ask-panel-hdr h3 { margin: 0; font-size: 0.95rem; font-weight: 700; color: var(--ink); }
.ask-panel-hdr span { font-size: 0.75rem; color: var(--muted); }

.stTabs [data-baseweb="tab-list"] { gap: 6px; margin-bottom: 8px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] {
  background: rgba(255,255,255,0.78);
  border: 1px solid var(--card-border);
  border-radius: 999px;
  padding: 4px 14px;
  font-size: 0.82rem;
  font-weight: 600;
}
.stTabs [aria-selected="true"] {
  background: #22c55e !important;
  color: #ffffff !important;
  border-color: #16a34a !important;
}

.stage {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-top: 4px solid #cbd5e1;
  border-radius: 10px;
  padding: 8px 10px;
  text-align: center;
  font-size: 0.82rem;
  font-weight: 600;
}
.stage.running { border-top-color: #0ea5e9; }
.stage.done { border-top-color: #22c55e; }
.stage.failed { border-top-color: #ef4444; }
.stage.skipped { border-top-color: #94a3b8; opacity: 0.75; }

.inv-footer {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 50%, #22c55e 100%);
  color: #ffffff;
  padding: 6px 18px;
  font-size: 0.76rem;
  font-weight: 700;
  text-align: center;
  z-index: 999;
}

@media (max-width: 768px) {
  .accent-kpi { min-height: 110px; }
  .inv-footer { font-size: 0.68rem; padding: 5px 10px; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "Custom...",
]

DEPARTMENTS = ["Stores", "Quality Control (QC)", "Production", "Planning"]


@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def load_embedder(name: str):
    return wf.get_embedder(name)


def get_default_key() -> str:
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "") or "")
        if secret_key:
            return secret_key
    except Exception:
        pass
    return str(os.environ.get("GROQ_API_KEY", "") or "")


def to_files(uploads):
    return [(u.name, u.getvalue()) for u in (uploads or [])]


def excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    return buf.getvalue()


def status_style(v):
    colors = {
        "Available": ("#dcfce7", "#166534"),
        "Partly blocked": ("#fef3c7", "#92400e"),
        "Unusable": ("#fee2e2", "#
