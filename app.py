"""
app.py - MatriAI UI & coordination layer.
Responsive, Streamlit-deployable inventory, BOM, documents, audit logs, RAG Q&A,
and role-based department dashboard.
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
from report_pdf import build_report_pdf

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
  padding-top: 3rem !important;
  padding-bottom: 1.2rem !important;
  padding-left: clamp(0.65rem, 1.4vw, 1.35rem) !important;
  padding-right: clamp(0.65rem, 1.4vw, 1.35rem) !important;
  max-width: 100% !important;
}

.inv-banner {
  position: relative;
  overflow: hidden;
  background: linear-gradient(115deg, #1d4ed8 0%, #0284c7 28%, #06b6d4 52%, #10b981 78%, #22c55e 100%);
  background-size: 260% 260%;
  animation: bannerFlow 9s ease-in-out infinite;
  border: 1px solid rgba(255, 255, 255, 0.35);
  border-radius: 16px;
  padding: 12px 20px;
  color: #ffffff;
  margin-bottom: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  box-shadow: 0 10px 26px rgba(2, 132, 199, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.32);
}
.inv-banner::before {
  content: "";
  position: absolute;
  top: 0;
  left: -75%;
  width: 55%;
  height: 100%;
  background: linear-gradient(
    105deg,
    rgba(255, 255, 255, 0) 0%,
    rgba(255, 255, 255, 0.24) 50%,
    rgba(255, 255, 255, 0) 100%
  );
  transform: skewX(-18deg);
  animation: bannerShine 6.5s ease-in-out infinite;
  pointer-events: none;
}
@keyframes bannerFlow {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
@keyframes bannerShine {
  0%   { left: -75%; opacity: 0; }
  20%  { opacity: 1; }
  55%  { left: 130%; opacity: 0; }
  100% { left: 130%; opacity: 0; }
}
@keyframes bannerFloat {
  0%, 100% { transform: translateY(0px) scale(1); }
  50%      { transform: translateY(-2px) scale(1.06); }
}
.inv-banner-icon {
  position: relative;
  z-index: 1;
  font-size: 1.65rem;
  filter: drop-shadow(0 2px 6px rgba(15, 23, 42, 0.25));
  animation: bannerFloat 3.4s ease-in-out infinite;
}
.inv-banner-left { display: flex; align-items: center; gap: 12px; min-width: 240px; }
.inv-banner h1 { margin: 0; font-size: clamp(1.05rem, 1.6vw, 1.3rem); font-weight: 800; color: #ffffff; }
.inv-banner p { margin: 2px 0 0; font-size: 0.72rem; color: rgba(255,255,255,0.92); text-transform: uppercase; }
.inv-banner-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.inv-chip {
  position: relative;
  z-index: 1;
  background: rgba(255,255,255,0.2);
  backdrop-filter: blur(6px);
  border: 1px solid rgba(255,255,255,0.38);
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #ffffff;
  white-space: nowrap;
  transition: transform 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
}
.inv-chip:hover {
  transform: translateY(-1px);
  background: rgba(255,255,255,0.3);
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
}
.inv-chip.is-ready::before {
  content: "";
  display: inline-block;
  width: 6px;
  height: 6px;
  margin-right: 6px;
  border-radius: 50%;
  background: #bbf7d0;
  vertical-align: middle;
  box-shadow: 0 0 8px #bbf7d0;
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
.accent-kpi.amber .accent-kpi-icon { background: linear-gradient(180deg, #f59e0b 0%, #d97706 100%); }
.accent-kpi.purple .accent-kpi-icon { background: linear-gradient(180deg, #a855f7 0%, #7e22ce 100%); }
.accent-kpi-body { padding: 12px 14px; display: flex; flex-direction: column; justify-content: center; min-width: 0; }
.accent-kpi-lbl { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
.accent-kpi-val { font-size: clamp(1.15rem, 1.5vw, 1.48rem); font-weight: 800; line-height: 1.15; color: #22c55e; word-break: break-word; }
.accent-kpi.cyan .accent-kpi-val { color: #0284c7; }
.accent-kpi.amber .accent-kpi-val { color: #d97706; }
.accent-kpi.purple .accent-kpi-val { color: #7e22ce; }
.accent-kpi-sub { font-size: 0.73rem; color: var(--muted); margin-top: 4px; }

[class*="st-key-gauge_"] {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  padding: 6px 8px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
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

.dept-lens-banner {
  background: #ffffff;
  border: 1.5px solid #93c5fd;
  border-left: 6px solid #1d4ed8;
  border-radius: 12px;
  padding: 10px 14px;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  box-shadow: 0 2px 6px rgba(29, 78, 216, 0.06);
}
.dept-lens-banner strong { color: #1e3a8a; font-size: 0.92rem; }
.dept-lens-banner span { color: #475569; font-size: 0.78rem; }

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

.stTabs [data-baseweb="tab-list"] {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  margin-bottom: 12px;
  background: rgba(255, 255, 255, 0.78);
  border: 1.5px solid #cbd5e1;
  border-radius: 999px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}
.stTabs [data-baseweb="tab-border"],
.stTabs [data-baseweb="tab-highlight"] {
  display: none !important;
}
.stTabs [data-baseweb="tab"] {
  background: #f1f5f9 !important;
  color: #0f172a !important;
  border: 1.5px solid #cbd5e1 !important;
  border-radius: 999px !important;
  padding: 4px 14px !important;
  margin: 0 !important;
  font-size: 0.78rem !important;
  font-weight: 700 !important;
  line-height: 1.3 !important;
  white-space: nowrap !important;
  transition: all 0.15s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
  background: #e2e8f0 !important;
  border-color: #64748b !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
  background: #16a34a !important;
  color: #ffffff !important;
  border-color: #15803d !important;
}
.stTabs [data-baseweb="tab-border"],
.stTabs [data-baseweb="tab-highlight"] {
  display: none !important;
}
.stTabs [data-baseweb="tab"] {
  position: relative;
  background: #ffffff !important;
  color: #0f172a !important;
  border: 2px solid #64748b !important;
  border-radius: 999px !important;
  padding: 7px 16px !important;
  margin: 0 !important;
  font-size: 0.82rem !important;
  font-weight: 700 !important;
  line-height: 1.25 !important;
  white-space: nowrap !important;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08) !important;
  transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease !important;
}
.stTabs [data-baseweb="tab"]:not(:last-child)::after {
  content: "";
  position: absolute;
  right: -6px;
  top: 20%;
  height: 60%;
  width: 2px;
  background: #cbd5e1;
  border-radius: 999px;
  pointer-events: none;
}
.stTabs [data-baseweb="tab"]:hover {
  border-color: #0284c7 !important;
  background: #e0f2fe !important;
  color: #0c4a6e !important;
  transform: translateY(-1px);
  box-shadow: 0 3px 8px rgba(2, 132, 199, 0.18) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, #15803d 0%, #22c55e 100%) !important;
  color: #ffffff !important;
  border: 2px solid #14532d !important;
  outline: 2px solid #86efac !important;
  outline-offset: -1px;
  border-radius: 999px !important;
  box-shadow: 0 4px 12px rgba(21, 128, 61, 0.32) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"]::after,
.stTabs [aria-selected="true"]::after {
  display: none !important;
}
.stTabs [data-baseweb="tab"] {
  position: relative;
  background: #ffffff !important;
  color: #0f172a !important;
  border: 2px solid #64748b !important;
  border-radius: 10px !important;
  padding: 7px 14px !important;
  margin: 0 !important;
  font-size: 0.82rem !important;
  font-weight: 700 !important;
  line-height: 1.25 !important;
  white-space: nowrap !important;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08) !important;
  transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease !important;
}
.stTabs [data-baseweb="tab"]:not(:last-child)::after {
  content: "";
  position: absolute;
  right: -6px;
  top: 18%;
  height: 64%;
  width: 2px;
  background: #cbd5e1;
  border-radius: 2px;
  pointer-events: none;
}
.stTabs [data-baseweb="tab"]:hover {
  border-color: #0284c7 !important;
  background: #e0f2fe !important;
  color: #0c4a6e !important;
  transform: translateY(-1px);
  box-shadow: 0 3px 8px rgba(2, 132, 199, 0.18) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, #15803d 0%, #22c55e 100%) !important;
  color: #ffffff !important;
  border: 2px solid #14532d !important;
  outline: 2px solid #86efac !important;
  outline-offset: -1px;
  box-shadow: 0 4px 12px rgba(21, 128, 61, 0.32) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"]::after,
.stTabs [aria-selected="true"]::after {
  display: none !important;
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

.inv-badge-wrap { display: flex; justify-content: center; margin: 0 0 8px; }
.inv-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 16px;
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 50%, #22c55e 100%);
  color: #ffffff;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  white-space: nowrap;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.45);
  box-shadow: 0 4px 14px rgba(29, 78, 216, 0.28);
}
.inv-badge-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #bbf7d0;
  animation: inv-pulse 2s infinite;
}
@keyframes inv-pulse {
  0%   { box-shadow: 0 0 0 0 rgba(187, 247, 208, 0.75); }
  70%  { box-shadow: 0 0 0 7px rgba(187, 247, 208, 0); }
  100% { box-shadow: 0 0 0 0 rgba(187, 247, 208, 0); }
}



@media (max-width: 768px) {
  .accent-kpi { min-height: 110px; }
  .inv-badge { font-size: 0.66rem; padding: 4px 12px; }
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

DEPT_META = {
    "Stores": {
        "icon": "🏬",
        "focus": "Physical stock, warehouse bays, reserved vs free inventory, and receiving queues.",
        "quick_prompts": [
            ("Bay Stock Summary", "Summarize usable and blocked stock by warehouse location/bay."),
            ("Reserved Lots", "Which grades or lots have high reserved quantities?"),
            ("Missing Heat #", "Are any inventory lines missing heat/batch numbers or locations?"),
            ("Receiving Queue", "What quantities are currently sitting in Pending QC?"),
        ],
    },
    "Quality Control (QC)": {
        "icon": "🔬",
        "focus": "QC holds, pending inspections, rejected/scrap lots, NCRs, and MTC document verification.",
        "quick_prompts": [
            ("QC Holds & NCRs", "List all QC holds, rejections, and non-conformances needing disposition."),
            ("Pending Inspection", "What grades and quantities are awaiting QC inspection?"),
            ("MTC Check", "List heat/batch numbers, grades, and key chemical/mechanical test values from MTCs."),
            ("Scrap Summary", "Summarize rejected material quantities and recommend segregation actions."),
        ],
    },
    "Production": {
        "icon": "🏭",
        "focus": "Shop-floor readiness, immediately usable grades, active work-order blockers, and material availability.",
        "quick_prompts": [
            ("Ready-to-Cut Stock", "Which grades have full usable stock ready for immediate production?"),
            ("Blocked WOs", "Which work orders or grades are blocked by shortages or QC holds?"),
            ("Top Usable Grades", "List the top grades by usable stock quantity."),
            ("Material Release", "What immediate actions are needed to release material to the shop floor?"),
        ],
    },
    "Planning": {
        "icon": "📋",
        "focus": "BOM coverage, shortage exposure, procurement triggers, and overall production readiness ratios.",
        "quick_prompts": [
            ("Shortage List", "List all BOM shortages and partial lines ranked by shortage quantity."),
            ("Executive Summary", "Summarize production readiness, usable stock %, and BOM coverage."),
            ("Procurement Action", "Which grades require immediate purchase or expedite requests?"),
            ("Risk Assessment", "What are the biggest inventory or traceability risks to the schedule?"),
        ],
    },
}


@st.cache_resource(show_spinner="Loading embedding model (first time only, ~90 MB)...")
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


def log_audit_event(action: str, department: str, details: str, reference: str = "—", severity: str = "Info") -> None:
    """Record an inventory or system event trigger in the Audit Logs."""
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "department": department,
        "action": action,
        "reference": reference,
        "severity": severity,
        "details": details,
    }
    st.session_state.setdefault("audit_logs", []).insert(0, entry)
    save_workspace_to_disk()


def status_style(v):
    colors = {
        "Available": ("#dcfce7", "#166534"),
        "Partly blocked": ("#fef3c7", "#92400e"),
        "Unusable": ("#fee2e2", "#991b1b"),
        "Partial": ("#fef3c7", "#92400e"),
        "Shortage": ("#fee2e2", "#991b1b"),
        "Standard": ("#f1f5f9", "#475569"),
    }
    pair = colors.get(v)
    if not pair:
        return ""
    bg, fg = pair
    return f"background-color:{bg}; color:{fg}; font-weight:600"


def ensure_inventory_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    defaults: dict[str, Any] = {
        "grade": "",
        "thickness": 0.0,
        "dimensions": "",
        "heat_no": "",
        "location": "Main Store",
        "total_qty": 0.0,
        "reserved": 0.0,
        "pending_qc": 0.0,
        "qc_hold": 0.0,
        "rejected": 0.0,
        "qc_notes": "",
        "handling": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    num_cols = ["thickness", "total_qty", "reserved", "pending_qc", "qc_hold", "rejected"]
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["usable_stock"] = (
        out["total_qty"] - out["reserved"] - out["pending_qc"] - out["qc_hold"] - out["rejected"]
    ).clip(lower=0.0)

    def _status(row):
        if row["total_qty"] <= 0 or row["usable_stock"] <= 0:
            return "Unusable"
        if row["usable_stock"] < row["total_qty"] * 0.99:
            return "Partly blocked"
        return "Available"

    out["stock_status"] = out.apply(_status, axis=1)
    return out.reset_index(drop=True)


def _missing_heat_mask(df: pd.DataFrame) -> pd.Series:
    if df is None or len(df) == 0 or "heat_no" not in df.columns:
        return pd.Series(dtype=bool)
    s = df["heat_no"]
    cleaned = s.where(s.notna(), "").astype(str).str.strip().str.lower()
    placeholders = {"", "nan", "none", "null", "n/a", "na", "-", "--", "---", "tbd", "unknown", "—"}
    return cleaned.isin(placeholders)


def safe_kpis(inv: pd.DataFrame) -> dict[str, float]:
    inv = ensure_inventory_schema(inv)
    try:
        k = dict(wf.inventory_kpis(inv))
    except Exception:
        k = {}
    k.setdefault("total_qty", float(inv["total_qty"].sum()))
    k.setdefault("total_lines", int(len(inv)))
    k.setdefault("usable_stock", float(inv["usable_stock"].sum()))
    k.setdefault("reserved", float(inv["reserved"].sum()))
    k.setdefault("pending_qc", float(inv["pending_qc"].sum()))
    k.setdefault("qc_hold", float(inv["qc_hold"].sum()))
    k.setdefault("rejected", float(inv["rejected"].sum()))
    return k


def save_workspace_to_disk() -> None:
    if not st.session_state.get("persist_state", False):
        return
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        compact_chat = []
        for m in st.session_state.get("chat", [])[-40:]:
            item = {"role": m.get("role", "user"), "content": m.get("content", "")}
            if m.get("hits"):
                item["hits"] = [
                    {
                        "label": h.get("label", "Document"),
                        "score": float(h.get("score", 0.0) or 0.0),
                        "text": str(h.get("text", ""))[:500],
                    }
                    for h in m["hits"][:3]
                ]
            compact_chat.append(item)

        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "inventory": st.session_state["inventory"].to_json(orient="records")
            if st.session_state.get("inventory") is not None
            else None,
            "bom": st.session_state["bom"].to_json(orient="records")
            if st.session_state.get("bom") is not None
            else None,
            "chat": compact_chat,
            "audit_logs": st.session_state.get("audit_logs", [])[:500],
            "doc_warn": st.session_state.get("doc_warn", []),
        }
        STATE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_workspace_from_disk() -> None:
    if not st.session_state.get("persist_state", False) or not STATE_FILE.exists():
        return
    try:
        payload = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if payload.get("inventory"):
            st.session_state["inventory"] = ensure_inventory_schema(
                pd.DataFrame(json.loads(payload["inventory"]))
            )
        if payload.get("bom"):
            st.session_state["bom"] = pd.DataFrame(json.loads(payload["bom"]))
        if isinstance(payload.get("chat"), list):
            st.session_state["chat"] = payload["chat"]
        if isinstance(payload.get("audit_logs"), list):
            st.session_state["audit_logs"] = payload["audit_logs"]
        if isinstance(payload.get("doc_warn"), list):
            st.session_state["doc_warn"] = payload["doc_warn"]
    except Exception:
        pass


def accent_kpi(col, icon: str, label: str, value: str, change: str, variant: str = "green"):
    cls = f"accent-kpi {variant}" if variant in ("cyan", "amber", "purple") else "accent-kpi"
    col.markdown(
        f"""
        <div class="{cls}">
          <div class="accent-kpi-icon">{icon}</div>
          <div class="accent-kpi-body">
            <div class="accent-kpi-lbl">{label}</div>
            <div class="accent-kpi-val">{value}</div>
            <div class="accent-kpi-sub">{change}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def gauge_kpi(col, title: str, value: float, max_val: float, color: str, suffix: str = ""):
    safe_max = max(float(max_val), 1.0)
    clamped = max(0.0, min(float(value), safe_max))
    fmt = ".1f" if suffix == "%" else ".2f"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clamped,
            number={"valueformat": fmt, "suffix": suffix, "font": {"size": 26, "color": "#1e293b"}},
            title={"text": f"<b>{title}</b>", "font": {"size": 12, "color": "#475569"}},
            domain={"x": [0.04, 0.96], "y": [0.0, 0.85]},
            gauge={
                "shape": "angular",
                "axis": {"range": [0, safe_max], "visible": False},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#e5e7eb",
                "borderwidth": 0,
            },
        )
    )
    fig.update_layout(
        height=170,
        autosize=True,
        margin=dict(l=6, r=6, t=10, b=6),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    key = "gauge_" + "".join(ch if ch.isalnum() else "_" for ch in title.lower())
    with col:
        with st.container(key=key):
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def build_llm(temperature: float):
    if st.session_state.get("offline"):
        return None
    keys = [("default key", get_default_key()), ("your key", st.session_state.get("user_key", ""))]
    llm = wf.LLMClient(st.session_state["model"], keys, temperature=temperature)
    return llm if llm.configured else None


def run_chat_question(q: str, top_k: int, temperature: float, scope: str = "All Sources", on_progress=None):
    def _step(pct: float, msg: str):
        if callable(on_progress):
            on_progress(pct, msg)

    _step(0.10, "Preparing question & context scope...")
    st.session_state["chat"].append({"role": "user", "content": q})
    index = st.session_state.get("index")
    inv = st.session_state.get("inventory") if scope in ("All Sources", "Inventory & BOM") else None
    bom = st.session_state.get("bom") if scope in ("All Sources", "Inventory & BOM") else None
    llm = build_llm(temperature)

    hits, srcs = [], []
    if index is not None and scope in ("All Sources", "Documents Only"):
        _step(0.35, "Searching indexed documents...")
        hits = index.search(q, top_k)
        srcs = list(dict.fromkeys(h.get("label", "Document") for h in hits))
    else:
        _step(0.35, "Checking inventory & BOM context...")

    _step(0.68, "Generating answer with Groq LLM...")
    try:
        if llm is None:
            raise wf.LLMUnavailable("No API key available, or offline mode is on.")
        ans = wf.answer_any_question(llm, q, hits, inventory=inv, bom=bom)
    except wf.LLMError as exc:
        _step(0.85, "LLM unavailable, preparing fallback excerpts...")
        if hits:
            ans = f"⚠️ Model unavailable ({exc}). Top matching excerpts:\n\n" + "\n\n".join(
                f"- **[{h.get('label', 'Doc')}]** {str(h.get('text', ''))[:240].strip()}..." for h in hits[:3]
            )
        else:
            ans = f"⚠️ Model unavailable ({exc}). Upload & index documents or check your Groq API key."

    _step(0.92, "Formatting response & sources...")
    if srcs:
        text = f"{ans}\n\n**Sources ({scope}):** " + "; ".join(f"`{s}`" for s in srcs)
    else:
        text = f"{ans}\n\n**Scope:** `{scope}`"
    st.session_state["chat"].append({"role": "assistant", "content": text, "hits": hits[:5]})
    save_workspace_to_disk()
    _step(1.0, "Done.")


def run_chat_with_progress(q: str, top_k: int, temperature: float, scope: str = "All Sources"):
    prog_slot = st.empty()
    bar = prog_slot.progress(0.05, text="Starting Q&A...")

    def _on_prog(pct: float, msg: str):
        bar.progress(max(0.0, min(1.0, pct)), text=msg)

    try:
        run_chat_question(q, top_k, temperature, scope=scope, on_progress=_on_prog)
    finally:
        prog_slot.empty()


def chat_to_markdown(chat: list[dict]) -> str:
    lines = ["# MatriAI Ask Q&A Export", ""]
    for m in chat:
        role = "User" if m.get("role") == "user" else "MatriAI"
        lines.append(f"### {role}\n{m.get('content', '')}\n")
    return "\n".join(lines)


defaults = {
    "inventory": None,
    "inv_warn": [],
    "bom": None,
    "bom_warn": [],
    "index": None,
    "chat": [],
    "audit_logs": [],
    "last_inv_sig": None,
    "last_bom_sig": None,
    "result": None,
    "result_pdf": None,
    "doc_warn": [],
    "top_metric": "Usable Stock",
    "persist_state": False,
    "workspace_loaded": False,
    "show_qa_export": False,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

if not st.session_state["workspace_loaded"]:
    load_workspace_from_disk()
    st.session_state["workspace_loaded"] = True

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.header("⚙️ Controls")
    st.caption("Select your department to tailor the main dashboard.")
    dept_lens = st.selectbox(
        "Department View",
        DEPARTMENTS,
        index=0,
        help="Switches the Dashboard tab to show KPIs, charts, action tables, and quick Q&A tailored to that department.",
    )

    st.divider()
    st.subheader("🤖 LLM Settings")
    choice = st.selectbox("Model", GROQ_MODELS, index=0)
    model = st.text_input("Custom model ID", value="openai/gpt-oss-20b") if choice == "Custom..." else choice
    st.session_state["model"] = model.strip() or "openai/gpt-oss-20b"
    default_key = get_default_key()
    st.session_state["user_key"] = st.text_input("Your Groq API key (optional)", type="password")
    st.caption(
        "🔑 Built-in: "
        + ("set" if default_key else "none")
        + " · Custom: "
        + ("set" if st.session_state["user_key"] else "none")
    )
    st.session_state["offline"] = st.checkbox("Offline mode (no LLM)", value=False)
    temperature = st.slider(
        "Temperature",
        0.0, 1.0, 0.2, 0.05,
        help="Controls LLM wording randomness. Keep 0.0–0.2 for factual QC & inventory answers.",
    )

    if st.button("Test connection", use_container_width=True):
        llm = build_llm(0.0)
        if llm is None:
            st.warning("No API key available (or offline mode is on).")
        else:
            try:
                llm.chat([{"role": "user", "content": "Reply with the word OK."}], max_tokens=20)
                st.success("Connection works.")
            except wf.LLMError as exc:
                st.error(f"Connection failed: {exc}")

    st.divider()
    st.subheader("📄 RAG & Indexing")
    top_k = st.slider(
        "Top-k chunks",
        1, 15, 6,
        help="Number of top document excerpts retrieved per question.",
    )
    header_row = st.number_input(
        "Excel header row (0 = first)",
        0, 30, 0,
        help="0-indexed row containing column headers in uploaded Excel/CSV files.",
    )
    with st.expander("Chunking & OCR (applied on build/rebuild)", expanded=False):
        chunk_size = st.slider("Chunk size (chars)", 300, 3000, 1000, 100)
        overlap = st.slider("Chunk overlap (chars)", 0, 500, 150, 25)
        ocr_ok, ocr_msg = wf.ocr_available()
        use_ocr = st.checkbox("OCR for scanned PDFs / images", value=ocr_ok, disabled=not ocr_ok)
        ocr_lang = st.text_input("OCR language code", value="eng", disabled=not ocr_ok)
        st.caption("🔎 OCR: " + (f"ready - {ocr_msg}" if ocr_ok else f"unavailable - {ocr_msg}"))

    c1, c2 = st.columns(2)
    if c1.button("🗑 Clear index", use_container_width=True):
        st.session_state["index"], st.session_state["chat"] = None, []
        log_audit_event("Index Cleared", dept_lens, "Cleared in-memory RAG document index and chat history.", "RAG Index", "Warning")
        st.rerun()
    rebuild = c2.button("🔁 Rebuild", use_container_width=True)

    st.divider()
    persist_next = st.checkbox(
        "Persist workspace locally",
        value=st.session_state["persist_state"],
        help="Saves inventory, BOM, chat & audit logs to local disk (single-user local deployments only).",
    )
    if persist_next != st.session_state["persist_state"]:
        st.session_state["persist_state"] = persist_next
        if persist_next:
            save_workspace_to_disk()

# ------------------------------------------------------------------ HEADER
inv_lbl = "Inventory ✓" if st.session_state["inventory"] is not None else "Inventory —"
bom_lbl = "BOM ✓" if st.session_state["bom"] is not None else "BOM —"
idx_obj = st.session_state["index"]
doc_lbl = f"Docs ({getattr(idx_obj, 'n_files', 0)}) ✓" if idx_obj is not None else "Docs —"

st.markdown(
    '<div class="inv-badge-wrap"><div class="inv-badge">'
    '<span class="inv-badge-dot"></span>Streamlit-Powered by AI-Groq-LLM'
    '</div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="inv-banner">
      <div class="inv-banner-left" style="position:relative;z-index:1;">
        <div class="inv-banner-icon">📦</div>
        <div>
          <h1>INVENTORY <span style="font-weight:500;">dashboard</span> · MatriAI</h1>
          <p>{DEPT_META[dept_lens]['icon']} {dept_lens} View · Manufacturing Analytics, Audit Logs &amp; Document Intelligence</p>
        </div>
      </div>
      <div class="inv-banner-right">
        <div class="inv-chip {'is-ready' if st.session_state['inventory'] is not None else ''}">{inv_lbl}</div>
        <div class="inv-chip {'is-ready' if st.session_state['bom'] is not None else ''}">{bom_lbl}</div>
        <div class="inv-chip {'is-ready' if idx_obj is not None else ''}">{doc_lbl}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ TABS
tab_dash, tab_inv, tab_bom, tab_rag, tab_audit, tab_wf = st.tabs(
    [
        f"{DEPT_META[dept_lens]['icon']} {dept_lens} Dashboard",
        "📦 Inventory",
        "🧾 BOM Analysis",
        "📄 Documents",
        "📝 Audit Logs",
        "🤖 AI Workflow",
    ]
)

with tab_inv:
    st.subheader("Inventory upload, search & lot management")
    ups = st.file_uploader(
        "Inventory files (Excel / CSV)",
        type=["xlsx", "xlsm", "xls", "csv"],
        accept_multiple_files=True,
        key="inv_up",
    )
    if ups:
        try:
            raw = wf.combine_tables(to_files(ups), int(header_row))
            cols_no_src = [c for c in raw.columns if c != "source_file"]
            raw_auto = wf.auto_map_columns(cols_no_src, wf.INV_SYNONYMS, wf.INV_FUZZY_ORDER) or {}

            def _norm_col_key(name: str) -> str:
                return "".join(ch if ch.isalnum() else " " for ch in str(name).lower()).split()

            norm_lookup = {" ".join(_norm_col_key(c)): c for c in cols_no_src}
            field_hints = {
                "grade": ["material grade", "grade", "steel grade", "spec", "material"],
                "heat_no": ["heat batch no", "heat no", "heat batch", "batch no", "heat", "lot no", "lot"],
                "location": ["location", "storage location", "warehouse", "bay", "rack", "bin"],
                "thickness": ["thickness", "thickness mm", "thick", "thk"],
                "dimensions": ["dimensions", "dimension", "size", "profile", "dims"],
                "total_qty": ["total qty", "total quantity", "total", "qty", "quantity", "stock"],
                "reserved": ["reserved qty", "reserved", "allocated", "alloc qty"],
                "pending_qc": ["pending qc qty", "pending qc", "pending inspection", "pqc", "awaiting qc", "qc pending"],
                "qc_hold": ["qc hold qty", "qc hold", "hold qty", "on hold", "quarantine"],
                "rejected": ["rejected qty", "rejected", "reject qty", "scrap", "ncr qty"],
            }

            auto: dict[str, str] = {}
            for fld in wf.INV_LABELS.keys():
                cand = raw_auto.get(fld)
                if cand in cols_no_src:
                    auto[fld] = cand
                    continue
                if cand is not None:
                    nk = " ".join(_norm_col_key(cand))
                    if nk in norm_lookup:
                        auto[fld] = norm_lookup[nk]
                        continue
                for hint in field_hints.get(fld, []):
                    if hint in norm_lookup:
                        auto[fld] = norm_lookup[hint]
                        break
                if fld not in auto:
                    for c in cols_no_src:
                        ck = " ".join(_norm_col_key(c))
                        if any(h in ck for h in field_hints.get(fld, [])):
                            auto[fld] = c
                            break

            upload_map_sig = (tuple(sorted(u.name for u in ups)), int(header_row), tuple(cols_no_src))
            if st.session_state.get("last_inv_map_sig") != upload_map_sig:
                st.session_state["last_inv_map_sig"] = upload_map_sig
                for fld in wf.INV_LABELS.keys():
                    st.session_state[f"inv_map_{fld}"] = auto.get(fld, "(none)")

            mapping = dict(auto)
            with st.expander("Column mapping", expanded=len(auto) < 6):
                opts = ["(none)"] + cols_no_src
                cols = st.columns(3)
                for i, (fld, label) in enumerate(wf.INV_LABELS.items()):
                    state_key = f"inv_map_{fld}"
                    if st.session_state.get(state_key) not in opts:
                        pre = auto.get(fld)
                        st.session_state[state_key] = pre if pre in opts else "(none)"
                    sel = cols[i % 3].selectbox(label, opts, key=state_key)
                    if sel == "(none)":
                        mapping.pop(fld, None)
                    else:
                        mapping[fld] = sel
            inv, warns = wf.normalize_inventory(raw, mapping)
            st.session_state["inventory"] = ensure_inventory_schema(inv)
            st.session_state["inv_warn"] = warns
            inv_sig = (tuple(sorted(u.name for u in ups)), len(st.session_state["inventory"]), int(header_row))
            if st.session_state.get("last_inv_sig") != inv_sig:
                st.session_state["last_inv_sig"] = inv_sig
                log_audit_event(
                    "Inventory Uploaded",
                    dept_lens,
                    f"Loaded {len(st.session_state['inventory'])} line(s) from {len(ups)} file(s): {', '.join(u.name for u in ups)}.",
                    ", ".join(u.name for u in ups),
                    "Info",
                )
            save_workspace_to_disk()
        except wf.DataError as exc:
            st.session_state["inventory"] = None
            st.error(str(exc))
            log_audit_event("Inventory Upload Failed", dept_lens, str(exc), "Upload", "Alert")

    inv = st.session_state["inventory"]
    for w in st.session_state["inv_warn"]:
        st.warning(w)

    with st.expander("➕ Add new material lot"):
        with st.form("add_lot_form", clear_on_submit=True):
            a1, a2, a3, a4 = st.columns(4)
            n_grade = a1.text_input("Grade*", placeholder="e.g. SA516 Gr.70")
            n_heat = a2.text_input("Heat / Batch #", placeholder="e.g. H-4091")
            n_thick = a3.number_input("Thickness (mm)", min_value=0.0, value=12.0, step=0.5)
            n_dim = a4.text_input("Dimensions", placeholder="e.g. 2400x6000")
            b1, b2, b3, b4, b5 = st.columns(5)
            n_loc = b1.text_input("Location", value="Bay A-1")
            n_qty = b2.number_input("Total Qty*", min_value=0.0, value=100.0, step=10.0)
            n_res = b3.number_input("Reserved", min_value=0.0, value=0.0, step=5.0)
            n_pqc = b4.number_input("Pending QC", min_value=0.0, value=0.0, step=5.0)
            n_hold = b5.number_input("QC Hold", min_value=0.0, value=0.0, step=5.0)
            if st.form_submit_button("Add Lot", type="primary"):
                if not n_grade.strip():
                    st.error("Grade is required.")
                else:
                    base_df = ensure_inventory_schema(inv) if inv is not None else ensure_inventory_schema(pd.DataFrame())
                    new_row = pd.DataFrame(
                        [
                            {
                                "grade": n_grade.strip(),
                                "heat_no": n_heat.strip(),
                                "thickness": float(n_thick),
                                "dimensions": n_dim.strip(),
                                "location": n_loc.strip() or "Main Store",
                                "total_qty": float(n_qty),
                                "reserved": float(n_res),
                                "pending_qc": float(n_pqc),
                                "qc_hold": float(n_hold),
                                "rejected": 0.0,
                                "qc_notes": "",
                            }
                        ]
                    )
                    st.session_state["inventory"] = ensure_inventory_schema(pd.concat([base_df, new_row], ignore_index=True))
                    log_audit_event(
                        "Lot Added",
                        dept_lens,
                        f"Added {n_grade.strip()} (Qty: {n_qty:g}, Loc: {n_loc.strip() or 'Main Store'}, Reserved: {n_res:g}, Pending QC: {n_pqc:g}, Hold: {n_hold:g}.",
                        f"{n_grade.strip()} / {n_heat.strip() or 'No Heat'}",
                        "Info",
                    )
                    save_workspace_to_disk()
                    st.rerun()

    if inv is None:
        st.info("Upload an inventory file or add a material lot above to begin.")
    else:
        inv = ensure_inventory_schema(inv)
        f1, f2, f3, f4, f5 = st.columns(5)
        q_search = f1.text_input("Search grade / heat / dims", placeholder="Type to filter...")
        grades = sorted([g for g in inv["grade"].dropna().astype(str).unique() if g])
        locs = sorted([l for l in inv["location"].dropna().astype(str).unique() if l])
        sel_grades = f2.multiselect("Grade", grades)
        sel_locs = f3.multiselect("Storage Location", locs)
        sel_status = f4.multiselect("Status", ["Available", "Partly blocked", "Unusable"])
        min_usable = f5.number_input("Min usable stock", min_value=0.0, value=0.0, step=10.0)

        mask = pd.Series(True, index=inv.index)
        if q_search.strip():
            needle = q_search.strip().lower()
            hay = (
                inv["grade"].astype(str)
                + " "
                + inv["heat_no"].astype(str)
                + " "
                + inv["dimensions"].astype(str)
                + " "
                + inv["location"].astype(str)
            ).str.lower()
            mask &= hay.str.contains(needle, regex=False)
        if sel_grades:
            mask &= inv["grade"].isin(sel_grades)
        if sel_locs:
            mask &= inv["location"].isin(sel_locs)
        if sel_status:
            mask &= inv["stock_status"].isin(sel_status)
        mask &= inv["usable_stock"] >= float(min_usable)

        filtered = inv[mask].copy()
        st.caption(f"Showing **{len(filtered)}** of **{len(inv)}** records.")

        edit_mode = st.toggle("Enable inline editing & disposition updates", value=False)
        if edit_mode:
            edited = st.data_editor(
                filtered,
                use_container_width=True,
                hide_index=True,
                num_rows="dynamic",
                height=340,
                key="inv_editor",
            )
            if st.button("💾 Save inventory edits", type="primary"):
                old_len = len(filtered)
                new_len = len(edited)
                remaining = inv.drop(index=filtered.index, errors="ignore")
                merged = ensure_inventory_schema(pd.concat([remaining, edited], ignore_index=True))
                st.session_state["inventory"] = merged
                log_audit_event(
                    "Inventory Edited",
                    dept_lens,
                    f"Saved inline inventory edits ({old_len} → {new_len} rows in filtered view; total now {len(merged)} rows).",
                    "Inline Editor",
                    "Warning",
                )
                save_workspace_to_disk()
                st.success("Inventory updated.")
                st.rerun()
        else:
            show = filtered.rename(
                columns={
                    **wf.INV_LABELS,
                    "heat_no": "Heat / Batch",
                    "location": "Location",
                    "usable_stock": "Usable Stock",
                    "stock_status": "Status",
                }
            )
            style_cols = [c for c in ("Status",) if c in show.columns]
            st.dataframe(
                show.style.map(status_style, subset=style_cols) if style_cols else show,
                use_container_width=True,
                hide_index=True,
                height=340,
            )

        d1, d2 = st.columns(2)
        if d1.download_button("⬇ CSV (filtered)", filtered.to_csv(index=False), "inventory_filtered.csv", use_container_width=True):
            log_audit_event("Inventory Exported", dept_lens, f"Exported {len(filtered)} filtered inventory rows to CSV.", "inventory_filtered.csv", "Info")
        if d2.download_button("⬇ Excel (filtered)", excel_bytes(filtered), "inventory_filtered.xlsx", use_container_width=True):
            log_audit_event("Inventory Exported", dept_lens, f"Exported {len(filtered)} filtered inventory rows to Excel.", "inventory_filtered.xlsx", "Info")

with tab_bom:
    st.subheader("Work order / BOM readiness")
    st.caption("Upload one or more BOM spreadsheets (Excel or CSV) to automatically calculate stock coverage and shortages.")

    bup = st.file_uploader(
        "Upload BOM file(s)",
        type=["xlsx", "xlsm", "xls", "csv"],
        accept_multiple_files=True,
        key="bom_up",
    )

    def _pick_bom_columns(df: pd.DataFrame) -> dict[str, str]:
        cols = [c for c in df.columns if c != "source_file"]
        raw_map = wf.auto_map_columns(cols, wf.BOM_SYNONYMS, wf.BOM_FUZZY_ORDER) or {}
        mp = {k: v for k, v in raw_map.items() if v in cols and str(v).strip() != ""}

        if "grade" not in mp and cols:
            grade_hints = ("grade", "material", "mat", "spec", "alloy", "item", "desc", "part", "plate", "steel")
            best_g = next(
                (c for c in cols if any(h in str(c).lower() for h in grade_hints)),
                cols[0],
            )
            mp["grade"] = best_g

        if "required_qty" not in mp and cols:
            qty_hints = ("req", "qty", "quantity", "wt", "weight", "kg", "ton", "need", "bom", "order", "total")
            scored = []
            for c in cols:
                if c == mp.get("grade"):
                    continue
                s = pd.to_numeric(df[c], errors="coerce")
                valid_cnt = int(s.notna().sum())
                if valid_cnt > 0:
                    hint_bonus = 1000 if any(h in str(c).lower() for h in qty_hints) else 0
                    scored.append((hint_bonus + valid_cnt, c))
            if scored:
                scored.sort(reverse=True)
                mp["required_qty"] = scored[0][1]

        if "wo_ref" not in mp and cols:
            wo_hints = ("wo", "work", "order", "job", "tag", "mark", "ref", "drawing", "dwg")
            best_w = next((c for c in cols if any(h in str(c).lower() for h in wo_hints)), None)
            if best_w and best_w != mp.get("grade"):
                mp["wo_ref"] = best_w

        return mp

    def _load_bom_frames(uploads_list, base_header: int) -> tuple[pd.DataFrame, list[str]]:
        frames = []
        notes = []
        for u in uploads_list:
            fname = u.name
            fbytes = u.getvalue()
            ext = Path(fname).suffix.lower()
            candidate_tables = []

            if ext in (".xlsx", ".xlsm", ".xls"):
                sheet_names = wf.list_excel_sheets(fname, fbytes) if hasattr(wf, "list_excel_sheets") else [None]
                if not sheet_names:
                    sheet_names = [None]
                for sh in sheet_names:
                    hdr_candidates = list(dict.fromkeys([base_header, 0, 1, 2, 3, 4, 5, 6, 7, 8]))
                    parsed = None
                    for h in hdr_candidates:
                        try:
                            tbl = wf.combine_tables([(fname, fbytes)], int(h), sheet_name=sh)
                            if tbl is None or tbl.empty:
                                continue
                            mp_try = _pick_bom_columns(tbl)
                            if "grade" in mp_try and "required_qty" in mp_try:
                                parsed = (tbl, mp_try, h)
                                break
                            if parsed is None:
                                parsed = (tbl, mp_try, h)
                        except Exception:
                            continue
                    if parsed is not None:
                        candidate_tables.append((sh, parsed))
            else:
                try:
                    tbl = wf.combine_tables([(fname, fbytes)], int(base_header))
                    candidate_tables.append((None, (tbl, _pick_bom_columns(tbl), base_header)))
                except Exception as exc:
                    notes.append(f"{fname}: {exc}")

            loaded_any = False
            for sh, (tbl, mp_try, used_h) in candidate_tables:
                try:
                    norm_df, warns = wf.normalize_bom(tbl, mp_try)
                    if norm_df is not None and len(norm_df) > 0:
                        if "source_file" not in norm_df.columns:
                            norm_df["source_file"] = fname if not sh else f"{fname} [{sh}]"
                        frames.append(norm_df)
                        notes.extend(warns)
                        loaded_any = True
                except wf.DataError:
                    # Final fallback if headers are non-standard across multi-sheet workbooks
                    if "grade" in mp_try and mp_try["grade"] in tbl.columns:
                        qty_col = mp_try.get("required_qty")
                        fallback = pd.DataFrame({
                            "wo_ref": tbl[mp_try["wo_ref"]].astype(str) if mp_try.get("wo_ref") in tbl.columns else "",
                            "grade": tbl[mp_try["grade"]].astype(str).str.strip(),
                            "required_qty": (
                                pd.to_numeric(tbl[qty_col], errors="coerce").fillna(0.0)
                                if qty_col in tbl.columns
                                else 0.0
                            ),
                            "source_file": fname if not sh else f"{fname} [{sh}]",
                        })
                        fallback = fallback[fallback["grade"] != ""].reset_index(drop=True)
                        if len(fallback) > 0:
                            frames.append(fallback)
                            loaded_any = True

            if not loaded_any:
                notes.append(f"Could not extract BOM rows from {fname}.")

        if not frames:
            raise wf.DataError("No usable BOM rows were found in the uploaded file(s).")
        combined_bom = pd.concat(frames, ignore_index=True)
        return combined_bom, notes

    if bup:
        try:
            bom, warns = _load_bom_frames(bup, int(header_row))
            st.session_state["bom"] = bom
            st.session_state["bom_warn"] = warns

            names = ", ".join(u.name for u in bup)
            bom_sig = (tuple(sorted(u.name for u in bup)), len(bom), int(header_row))
            if st.session_state.get("last_bom_sig") != bom_sig:
                st.session_state["last_bom_sig"] = bom_sig
                log_audit_event("BOM Uploaded", dept_lens, f"Loaded {len(bom)} BOM line(s) from {names}.", names, "Info")
            save_workspace_to_disk()
        except Exception as exc:
            st.session_state["bom"] = None
            st.error(f"Unable to read BOM file: {exc}")
            log_audit_event("BOM Upload Failed", dept_lens, str(exc), ", ".join(u.name for u in bup), "Alert")

    bom_df = st.session_state.get("bom")
    if bom_df is None or len(bom_df) == 0:
        st.info("Upload a BOM Excel or CSV file above to immediately view readiness results.")
    elif st.session_state.get("inventory") is None:
        st.warning("BOM loaded. Upload your **Inventory** file in the Inventory tab to calculate coverage and shortages.")
        st.dataframe(bom_df, use_container_width=True, hide_index=True, height=320)
    else:
        res = wf.analyze_bom(ensure_inventory_schema(st.session_state["inventory"]), bom_df)
        st_col = "Status" if "Status" in res.columns else None
        n_total = len(res)
        n_short = int((res["Status"] == "Shortage").sum()) if st_col else 0
        n_part = int((res["Status"] == "Partial").sum()) if st_col else 0
        n_avail = int((res["Status"] == "Available").sum()) if st_col else n_total

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("BOM Lines", n_total)
        m2.metric("Available", n_avail)
        m3.metric("Partial", n_part)
        m4.metric("Shortages", n_short)

        st.dataframe(
            res.style.map(status_style, subset=["Status"]) if st_col else res,
            use_container_width=True,
            hide_index=True,
            height=360,
        )

        short = res[res["Status"] != "Available"] if st_col else res.iloc[0:0]
        exp1, exp2 = st.columns(2)
        if exp1.download_button(
            "⬇ Export Full BOM Analysis (Excel)",
            excel_bytes(res),
            "bom_readiness_analysis.xlsx",
            use_container_width=True,
        ):
            log_audit_event("BOM Report Exported", dept_lens, f"Exported {len(res)} BOM readiness row(s).", "bom_readiness_analysis.xlsx", "Info")
        if exp2.download_button(
            "⬇ Export Shortage Report (Excel)",
            excel_bytes(short),
            "shortage_report.xlsx",
            disabled=len(short) == 0,
            use_container_width=True,
        ):
            log_audit_event("Shortage Report Exported", dept_lens, f"Exported {len(short)} shortage/partial BOM line(s).", "shortage_report.xlsx", "Info")

with tab_rag:
    st.subheader("Upload & index documents")
    dups = st.file_uploader(
        "MTCs, specs, inspection records (PDF / Excel / CSV / scanned images)",
        type=["pdf", "xlsx", "xlsm", "xls", "csv", "png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files=True,
        key="doc_up",
    )
    if dups and (st.button("Build index", type="primary") or rebuild):
        with st.status("Extracting text...", expanded=True) as xs:
            chunks, warns = wf.extract_chunks(
                to_files(dups),
                chunk_size,
                overlap,
                int(header_row),
                ocr=use_ocr,
                ocr_lang=(ocr_lang.strip() or "eng"),
                progress=lambda m: xs.write(m),
            )
            xs.update(label=f"Extracted {len(chunks)} chunks", state="complete", expanded=False)
        st.session_state["doc_warn"] = warns
        try:
            bar = st.progress(0.0, text="Embedding chunks...")
            embedder = load_embedder(wf.DEFAULT_EMBED_MODEL)
            st.session_state["index"] = wf.build_index(
                chunks,
                wf.default_embed_fn(embedder=embedder),
                lambda f: bar.progress(f, text="Embedding chunks..."),
            )
            bar.empty()
            log_audit_event(
                "Documents Indexed",
                dept_lens,
                f"Indexed {len(chunks)} chunks from {st.session_state['index'].n_files} file(s) using {st.session_state['index'].mode}.",
                f"{st.session_state['index'].n_files} file(s)",
                "Info",
            )
            save_workspace_to_disk()
            st.success(f"Indexed {len(chunks)} chunks from {st.session_state['index'].n_files} file(s).")
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")
            log_audit_event("Document Indexing Failed", dept_lens, str(exc), "RAG Index", "Alert")
    elif rebuild and not dups:
        st.info("Upload documents first, then rebuild.")
    for w in st.session_state["doc_warn"]:
        st.warning(w)
    if st.session_state["index"] is not None:
        idx = st.session_state["index"]
        st.info(
            f"Index ready: **{len(idx.chunks)}** chunks across **{idx.n_files}** file(s). "
            f"Search mode: **{idx.mode}**. Note: index is in-memory per session; rebuild after container restarts."
        )
        if idx.embeddings is None:
            st.warning("Semantic model unavailable, using keyword (TF-IDF) search only.")

with tab_audit:
    st.subheader(f"Inventory Audit Logs & Action Triggers · {dept_lens}")
    st.caption("Chronological record of uploads, lot additions, inline edits, exports, document indexing, and manual inventory events.")

    logs = st.session_state.get("audit_logs", [])
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Logged Events", len(logs))
    m2.metric("Warnings / Edits", sum(1 for e in logs if e.get("severity") == "Warning"))
    m3.metric("Alerts / Failures", sum(1 for e in logs if e.get("severity") == "Alert"))

    with st.expander("➕ Log manual inventory event / trigger"):
        with st.form("manual_audit_form", clear_on_submit=True):
            c_a, c_b, c_c = st.columns(3)
            ev_action = c_a.selectbox(
                "Event / Action",
                ["Stock Adjustment", "QC Hold Placed", "QC Released", "NCR Raised", "Lot Moved", "Cycle Count", "Other"],
            )
            ev_sev = c_b.selectbox("Severity", ["Info", "Warning", "Alert"])
            ev_ref = c_c.text_input("Lot / Heat / WO Reference", placeholder="e.g. Heat H-4091 / WO-104")
            ev_details = st.text_area("Event Details", height=70, placeholder="Describe what triggered this event or action taken...")
            if st.form_submit_button("Record Audit Event", type="primary"):
                if ev_details.strip():
                    log_audit_event(ev_action, dept_lens, ev_details.strip(), ev_ref.strip() or "—", ev_sev)
                    st.success("Audit event recorded.")
                    st.rerun()

    if not logs:
        st.info("No audit log events recorded yet. Upload inventory, add/edit lots, export reports, or record an event above.")
    else:
        log_df = pd.DataFrame(logs)[["timestamp", "department", "action", "reference", "severity", "details"]].rename(
            columns={
                "timestamp": "Timestamp",
                "department": "Department",
                "action": "Action / Trigger",
                "reference": "Reference",
                "severity": "Severity",
                "details": "Details",
            }
        )
        f1, f2, f3 = st.columns(3)
        f_dept = f1.multiselect("Filter Department", sorted(log_df["Department"].unique().tolist()))
        f_sev = f2.multiselect("Filter Severity", ["Info", "Warning", "Alert"])
        f_q = f3.text_input("Search logs", placeholder="Grade, heat, action, file...")

        filtered_logs = log_df.copy()
        if f_dept:
            filtered_logs = filtered_logs[filtered_logs["Department"].isin(f_dept)]
        if f_sev:
            filtered_logs = filtered_logs[filtered_logs["Severity"].isin(f_sev)]
        if f_q.strip():
            needle = f_q.strip().lower()
            hay = filtered_logs.astype(str).agg(" ".join, axis=1).str.lower()
            filtered_logs = filtered_logs[hay.str.contains(needle, regex=False)]

        st.dataframe(filtered_logs, use_container_width=True, hide_index=True, height=340)

        a1, a2, a3 = st.columns(3)
        a1.download_button(
            "⬇ Export Audit Logs (CSV)",
            filtered_logs.to_csv(index=False),
            "matriai_audit_logs.csv",
            use_container_width=True,
        )
        a2.download_button(
            "⬇ Export Audit Logs (Excel)",
            excel_bytes(filtered_logs),
            "matriai_audit_logs.xlsx",
            use_container_width=True,
        )
        if a3.button("🗑 Clear Audit Logs", use_container_width=True):
            st.session_state["audit_logs"] = []
            save_workspace_to_disk()
            st.rerun()

# --------------------------------------------------------- DEPARTMENT DASHBOARD
with tab_dash:
    inv, bom, idx = st.session_state["inventory"], st.session_state["bom"], st.session_state["index"]
    meta = DEPT_META[dept_lens]
    audit_logs = st.session_state.get("audit_logs", [])
    dept_events = sum(1 for e in audit_logs if e.get("department") == dept_lens)

    st.markdown(
        f"""
        <div class="dept-lens-banner">
          <div>
            <strong>{meta['icon']} {dept_lens} Dashboard</strong><br/>
            <span>{meta['focus']}</span>
          </div>
          <div class="ops-pill">{dept_lens} Audit Events: {dept_events}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if inv is not None:
        inv_df = ensure_inventory_schema(inv)
        k = safe_kpis(inv_df)
        total_qty = max(float(k["total_qty"]), 1.0)
        usable_qty = float(k["usable_stock"])
        reserved_qty = float(k["reserved"])
        pqc_qty = float(k["pending_qc"])
        hold_qty = float(k["qc_hold"])
        rej_qty = float(k["rejected"])
        blocked_qty = reserved_qty + pqc_qty + hold_qty + rej_qty

        # ==================== 1. STORES DASHBOARD ====================
        if dept_lens == "Stores":
            n_bays = int(inv_df["location"].replace("", pd.NA).dropna().nunique())
            missing_heat = int(_missing_heat_mask(inv_df).sum())
            k1, k2, g1, g2, g3 = st.columns([1.15, 1.15, 1.0, 1.0, 1.0], gap="small")
            accent_kpi(k1, "🏬", "Total Physical Stock", wf.fmt_num(k["total_qty"]), f"Active Bays: {n_bays} · Lines: {int(k['total_lines'])}", "green")
            accent_kpi(k2, "📦", "Reserved / Allocated", wf.fmt_num(reserved_qty), f"Missing Heat #: {missing_heat}", "amber")
            gauge_kpi(g1, "FREE USABLE %", (usable_qty / total_qty) * 100.0, 100.0, "#22c55e", suffix="%")
            gauge_kpi(g2, "RESERVED %", (reserved_qty / total_qty) * 100.0, 100.0, "#f59e0b", suffix="%")
            gauge_kpi(g3, "PENDING QC %", (pqc_qty / total_qty) * 100.0, 100.0, "#06b6d4", suffix="%")

            left_col, right_col = st.columns([1.5, 1.0], gap="small")
            with left_col:
                st.markdown('<div class="viz-card"><div class="viz-title">Warehouse Bay Stock Breakdown</div><div class="viz-note">Usable, reserved, and QC-blocked stock by storage location</div>', unsafe_allow_html=True)
                loc_df = (
                    inv_df.groupby("location", as_index=False)[["usable_stock", "reserved", "pending_qc", "qc_hold", "rejected"]]
                    .sum()
                    .sort_values("usable_stock", ascending=False)
                )
                loc_df["QC / Hold"] = loc_df["pending_qc"] + loc_df["qc_hold"] + loc_df["rejected"]
                fig_loc = go.Figure()
                fig_loc.add_bar(x=loc_df["location"], y=loc_df["usable_stock"], name="Usable", marker_color="#22c55e")
                fig_loc.add_bar(x=loc_df["location"], y=loc_df["reserved"], name="Reserved", marker_color="#fbbf24")
                fig_loc.add_bar(x=loc_df["location"], y=loc_df["QC / Hold"], name="QC/Hold/Rej", marker_color="#ef4444")
                fig_loc.update_layout(barmode="stack", height=290, margin=dict(l=6, r=6, t=6, b=6), paper_bgcolor="#fff", plot_bgcolor="#fff", legend=dict(orientation="h", y=1.14, x=0))
                st.plotly_chart(fig_loc, use_container_width=True, config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)
            with right_col:
                st.markdown('<div class="viz-card"><div class="viz-title">Stores Action Queue</div><div class="viz-note">Lots missing Heat/Batch # or awaiting QC receipt</div>', unsafe_allow_html=True)
                attn_df = inv_df[_missing_heat_mask(inv_df) | (inv_df["pending_qc"] > 0)][["grade", "heat_no", "location", "total_qty", "pending_qc"]].head(15)
                if attn_df.empty:
                    st.success("All inventory lots have Heat/Batch numbers and no pending QC receipts.")
                else:
                    st.dataframe(attn_df, use_container_width=True, hide_index=True, height=290)
                st.markdown("</div>", unsafe_allow_html=True)

        # ==================== 2. QUALITY CONTROL (QC) DASHBOARD ====================
        elif dept_lens == "Quality Control (QC)":
            qc_flagged_lines = int(((inv_df["qc_hold"] > 0) | (inv_df["pending_qc"] > 0) | (inv_df["rejected"] > 0)).sum())
            k1, k2, g1, g2, g3 = st.columns([1.15, 1.15, 1.0, 1.0, 1.0], gap="small")
            accent_kpi(k1, "🛑", "QC Hold + Rejected", wf.fmt_num(hold_qty + rej_qty), f"Flagged Lots: {qc_flagged_lines}", "purple")
            accent_kpi(k2, "🔍", "Pending QC Inspection", wf.fmt_num(pqc_qty), f"MTC Chunks Indexed: {len(idx.chunks) if idx else 0}", "cyan")
            gauge_kpi(g1, "HOLD %", (hold_qty / total_qty) * 100.0, 100.0, "#a855f7", suffix="%")
            gauge_kpi(g2, "PENDING QC %", (pqc_qty / total_qty) * 100.0, 100.0, "#06b6d4", suffix="%")
            gauge_kpi(g3, "REJECTED %", (rej_qty / total_qty) * 100.0, 100.0, "#ef4444", suffix="%")

            left_col, right_col = st.columns([1.0, 1.5], gap="small")
            with left_col:
                st.markdown('<div class="viz-card"><div class="viz-title">QC Status Distribution</div><div class="viz-note">Volume locked in inspection, hold, and scrap</div>', unsafe_allow_html=True)
                qc_df = pd.DataFrame({
                    "Category": ["Pending QC", "QC Hold", "Rejected", "Usable Passed"],
                    "Qty": [pqc_qty, hold_qty, rej_qty, usable_qty],
                })
                fig_qc = px.bar(
                    qc_df, x="Category", y="Qty", color="Category",
                    color_discrete_map={"Pending QC": "#06b6d4", "QC Hold": "#a855f7", "Rejected": "#ef4444", "Usable Passed": "#22c55e"},
                )
                fig_qc.update_layout(height=290, margin=dict(l=6, r=6, t=6, b=6), paper_bgcolor="#fff", plot_bgcolor="#fff", showlegend=False)
                st.plotly_chart(fig_qc, use_container_width=True, config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)
            with right_col:
                st.markdown('<div class="viz-card"><div class="viz-title">Lots Requiring QC Disposition</div><div class="viz-note">Filtered to Pending QC, QC Hold, or Rejected stock</div>', unsafe_allow_html=True)
                qc_lots = inv_df[(inv_df["pending_qc"] > 0) | (inv_df["qc_hold"] > 0) | (inv_df["rejected"] > 0)][
                    ["grade", "heat_no", "location", "pending_qc", "qc_hold", "rejected", "stock_status"]
                ].sort_values(["qc_hold", "rejected", "pending_qc"], ascending=False)
                if qc_lots.empty:
                    st.success("Zero lots currently on QC Hold, Pending QC, or Rejected.")
                else:
                    st.dataframe(qc_lots.style.map(status_style, subset=["stock_status"]), use_container_width=True, hide_index=True, height=290)
                st.markdown("</div>", unsafe_allow_html=True)

        # ==================== 3. PRODUCTION DASHBOARD ====================
        elif dept_lens == "Production":
            usable_idx = round((usable_qty / total_qty) * 10.0, 2)
            n_avail_lots = int((inv_df["stock_status"] == "Available").sum())
            n_blocked_lots = int((inv_df["stock_status"] != "Available").sum())
            k1, k2, g1, g2, g3 = st.columns([1.15, 1.15, 1.0, 1.0, 1.0], gap="small")
            accent_kpi(k1, "🏭", "Ready-to-Use Stock", wf.fmt_num(usable_qty), f"Available Lots: {n_avail_lots}", "green")
            accent_kpi(k2, "🚧", "Blocked from Floor", wf.fmt_num(blocked_qty), f"Blocked/Partial Lots: {n_blocked_lots}", "amber")
            gauge_kpi(g1, "USABLE INDEX", usable_idx, 10.0, "#22c55e")
            gauge_kpi(g2, "READINESS RATIO", min(1.0, usable_qty / total_qty), 1.0, "#2563eb")
            gauge_kpi(g3, "BLOCKED %", (blocked_qty / total_qty) * 100.0, 100.0, "#f59e0b", suffix="%")

            left_col, right_col = st.columns([1.3, 1.1], gap="small")
            with left_col:
                st.markdown('<div class="viz-card"><div class="viz-title">Top 10 Grades Ready for Production</div><div class="viz-note">Toggle between usable stock and total inventory</div>', unsafe_allow_html=True)
                metric_col = "usable_stock" if st.session_state["top_metric"] == "Usable Stock" else "total_qty"
                top_df = inv_df.groupby("grade", as_index=False)[metric_col].sum().sort_values(metric_col, ascending=True).tail(10)
                fig_top = px.bar(top_df, x=metric_col, y="grade", orientation="h", color_discrete_sequence=["#22c55e"])
                fig_top.update_layout(height=270, margin=dict(l=6, r=10, t=6, b=6), paper_bgcolor="#fff", plot_bgcolor="#fff", yaxis_title="", xaxis_title=st.session_state["top_metric"])
                st.plotly_chart(fig_top, use_container_width=True, config={"displayModeBar": False})
                t1, t2 = st.columns(2)
                if t1.button("Usable Stock", key="prod_top_u", type="primary" if st.session_state["top_metric"] == "Usable Stock" else "secondary", use_container_width=True):
                    st.session_state["top_metric"] = "Usable Stock"
                    st.rerun()
                if t2.button("Total Qty", key="prod_top_t", type="primary" if st.session_state["top_metric"] == "Total Qty" else "secondary", use_container_width=True):
                    st.session_state["top_metric"] = "Total Qty"
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
            with right_col:
                st.markdown('<div class="viz-card"><div class="viz-title">Work-Order Readiness Snapshot</div><div class="viz-note">Live BOM coverage for shop-floor scheduling</div>', unsafe_allow_html=True)
                if bom is not None and len(bom) > 0:
                    bom_res = wf.analyze_bom(inv_df, bom)
                    st.dataframe(bom_res.style.map(status_style, subset=["Status"]), use_container_width=True, hide_index=True, height=305)
                else:
                    st.info("Upload a BOM in the **BOM Analysis** tab to see work-order material readiness.")
                st.markdown("</div>", unsafe_allow_html=True)

        # ==================== 4. PLANNING DASHBOARD ====================
        else:
            bom_res = wf.analyze_bom(inv_df, bom) if (bom is not None and len(bom) > 0) else None
            if bom_res is not None:
                n_bom = len(bom_res)
                n_avail = int((bom_res["Status"] == "Available").sum())
                n_short = int((bom_res["Status"] == "Shortage").sum())
                tot_short_qty = float(bom_res["Shortage"].sum())
                cov_pct = (n_avail / n_bom * 100.0) if n_bom else 0.0
            else:
                n_bom, n_avail, n_short, tot_short_qty, cov_pct = 0, 0, 0, 0.0, 0.0

            k1, k2, g1, g2, g3 = st.columns([1.15, 1.15, 1.0, 1.0, 1.0], gap="small")
            accent_kpi(k1, "📋", "Total Inventory", wf.fmt_num(k["total_qty"]), f"Usable: {wf.fmt_num(usable_qty)}", "green")
            accent_kpi(k2, "⚠️", "BOM Shortage Qty", wf.fmt_num(tot_short_qty), f"Shortage Lines: {n_short} / {n_bom}", "amber")
            gauge_kpi(g1, "BOM COVERAGE %", cov_pct, 100.0, "#22c55e", suffix="%")
            gauge_kpi(g2, "READINESS RATIO", min(1.0, usable_qty / total_qty), 1.0, "#2563eb")
            gauge_kpi(g3, "HOLD / QC %", ((pqc_qty + hold_qty) / total_qty) * 100.0, 100.0, "#fbbf24", suffix="%")

            left_col, right_col = st.columns([1.05, 1.4], gap="small")
            with left_col:
                st.markdown('<div class="viz-card"><div class="viz-title">BOM Readiness &amp; Shortage Exposure</div><div class="viz-note">Count of work-order lines by availability status</div>', unsafe_allow_html=True)
                if bom_res is not None:
                    sc = bom_res["Status"].value_counts().reindex(["Available", "Partial", "Shortage"], fill_value=0).reset_index()
                    sc.columns = ["Status", "Lines"]
                    fig_b = px.bar(sc, x="Status", y="Lines", color="Status", color_discrete_map={"Available": "#22c55e", "Partial": "#f59e0b", "Shortage": "#ef4444"})
                    fig_b.update_layout(height=280, margin=dict(l=6, r=6, t=6, b=6), paper_bgcolor="#fff", plot_bgcolor="#fff", showlegend=False)
                    st.plotly_chart(fig_b, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.caption("Upload a BOM in the **BOM Analysis** tab to populate coverage charts.")
                st.markdown("</div>", unsafe_allow_html=True)
            with right_col:
                st.markdown('<div class="viz-card"><div class="viz-title">Priority Procurement / Expedite List</div><div class="viz-note">Partial and shortage lines ranked by missing quantity</div>', unsafe_allow_html=True)
                if bom_res is not None:
                    short_df = bom_res[bom_res["Status"] != "Available"].sort_values("Shortage", ascending=False)
                    if short_df.empty:
                        st.success("All BOM lines are fully covered by usable stock.")
                    else:
                        st.dataframe(short_df.style.map(status_style, subset=["Status"]), use_container_width=True, hide_index=True, height=280)
                else:
                    st.info("Upload a BOM to generate your procurement & shortage priority list.")
                st.markdown("</div>", unsafe_allow_html=True)

        # Shared bottom status strip
        doc_chunks = len(idx.chunks) if idx is not None else 0
        st.markdown(
            f"""
            <div class="ops-strip">
              <div><strong>Operational Readiness:</strong> Active View <code>{dept_lens}</code></div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <span class="ops-pill">Audit Events: {len(audit_logs)}</span>
                <span class="ops-pill">Indexed MTC/Spec Chunks: {doc_chunks}</span>
                <span class="ops-pill">QC Hold + Pending: {wf.fmt_num(hold_qty + pqc_qty)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(f"Upload an inventory file in the **Inventory** tab to populate the **{dept_lens}** dashboard. You can still ask questions below.")

    # Role-tailored Ask Q&A panel
    st.markdown(
        f"""
        <div class="ask-panel">
          <div class="ask-panel-hdr">
            <h3>💬 Ask Q&amp;A Assistant ({dept_lens})</h3>
            <span>Query uploaded MTCs, specs, inspection records, inventory &amp; BOM with citations</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c_scope, c_q1, c_q2, c_q3, c_q4 = st.columns([1.2, 1, 1, 1, 1], gap="small")
    scope = c_scope.selectbox("Scope", ["All Sources", "Documents Only", "Inventory & BOM"], label_visibility="collapsed")
    for col_w, (lbl, full_q) in zip([c_q1, c_q2, c_q3, c_q4], meta["quick_prompts"]):
        if col_w.button(lbl, key=f"inv_qp_{dept_lens}_{lbl}", use_container_width=True):
            run_chat_with_progress(full_q, top_k, temperature, scope=scope)
            st.rerun()

    chat_box = st.container(height=210, border=True)
    with chat_box:
        if not st.session_state["chat"]:
            st.caption(f"Ask a {dept_lens} question about your uploaded documents, inventory, or BOM.")
        for m in st.session_state["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("hits"):
                    with st.expander("View retrieved excerpts"):
                        for h in m["hits"]:
                            score_val = float(h.get("score", 0.0) or 0.0)
                            st.markdown(f"**{h.get('label', 'Document')}** (score: {score_val:.3f})")
                            st.caption(str(h.get("text", ""))[:400])

    with st.form("inv_ask_form", clear_on_submit=True):
        f_in, f_ask, f_clr, f_dl = st.columns([5.2, 1.0, 0.9, 1.1], gap="small")
        user_q = f_in.text_input("Ask a question", placeholder=f"Ask MatriAI ({dept_lens})...", label_visibility="collapsed")
        ask_go = f_ask.form_submit_button("Ask", type="primary", use_container_width=True)
        clr_go = f_clr.form_submit_button("Clear", use_container_width=True)
        exp_go = f_dl.form_submit_button("Export Q&A", use_container_width=True)

    if clr_go:
        st.session_state["chat"] = []
        st.session_state["show_qa_export"] = False
        save_workspace_to_disk()
        st.rerun()
    if ask_go and user_q.strip():
        run_chat_with_progress(user_q.strip(), top_k, temperature, scope=scope)
        st.rerun()
    if exp_go and st.session_state["chat"]:
        st.session_state["show_qa_export"] = True
    if st.session_state.get("show_qa_export") and st.session_state["chat"]:
        st.download_button(
            "⬇ Download Q&A (.md)",
            chat_to_markdown(st.session_state["chat"]),
            "matriai_qa_transcript.md",
            use_container_width=True,
        )

ICONS = {"pending": "⚪", "running": "🔵", "done": "✅", "failed": "❌", "skipped": "⏭"}
STAGES = [("planning", "1 · Planning"), ("generation", "2 · Generation"), ("refinement", "3 · Refinement")]


def tracker_html(status: dict) -> str:
    cells = "".join(
        f'<div style="flex:1;min-width:160px"><div class="stage {status[s]}">{ICONS[status[s]]} {lbl}</div></div>'
        for s, lbl in STAGES
    )
    return f'<div style="display:flex;gap:10px;flex-wrap:wrap">{cells}</div>'


with tab_wf:
    st.subheader("Production Readiness Report workflow")
    goal = st.text_area("Goal", value=wf.DEFAULT_GOAL, height=80)
    mx = st.slider("Max refinement loops", 0, 2, 1)
    run = st.button("▶ Run workflow", type="primary")
    track, bar = st.empty(), st.empty()
    live = {s: "pending" for s, _ in STAGES}
    if run:
        inputs = wf.WorkflowInputs(
            st.session_state["inventory"],
            st.session_state["bom"],
            st.session_state["index"],
            st.session_state["inv_warn"] + st.session_state["bom_warn"],
        )
        if inputs.inventory is None and inputs.bom is None and inputs.index is None:
            st.error("Nothing to analyse. Upload inventory, a BOM and/or documents first.")
        else:
            llm = build_llm(temperature)
            pb = bar.progress(0.0, text="Starting...")
            track.markdown(tracker_html(live), unsafe_allow_html=True)

            def on_progress(e):
                live[e["stage"]] = e["state"]
                track.markdown(tracker_html(live), unsafe_allow_html=True)
                pb.progress(min(1.0, e["progress"]), text=e["message"])

            with st.spinner("Running workflow..."):
                st.session_state["result"] = wf.run_workflow(goal, inputs, llm, top_k, mx, on_progress)
            log_audit_event("AI Workflow Executed", dept_lens, f"Completed 3-stage Production Readiness Report (max refinements: {mx}).", "AI Workflow", "Info")
            st.session_state["result_pdf"] = None
            try:
                inv_pdf = ensure_inventory_schema(inputs.inventory) if inputs.inventory is not None else None
                bom_res = None
                if inv_pdf is not None and inputs.bom is not None and len(inputs.bom) > 0:
                    bom_res = wf.analyze_bom(inv_pdf, inputs.bom)
                pdf_meta = {
                    "dept_lens": dept_lens,
                    "model": (getattr(llm, "model", None) if llm is not None and getattr(llm, "configured", False) else None),
                    "inventory_lines": 0 if inv_pdf is None else len(inv_pdf),
                    "bom_lines": 0 if inputs.bom is None else len(inputs.bom),
                    "doc_chunks": 0 if inputs.index is None else len(inputs.index.chunks),
                }
                st.session_state["result_pdf"] = {
                    "bytes": build_report_pdf(st.session_state["result"].final_report, goal, inv_pdf, bom_res, pdf_meta),
                    "name": f"MatriAI_Production_Readiness_Report_{datetime.now():%Y%m%d_%H%M}.pdf",
                }
            except Exception as exc:
                st.warning(f"PDF report could not be generated: {exc}")
            pb.progress(1.0, text="Finished")
    ctx = st.session_state["result"]
    if ctx is not None:
        track.markdown(tracker_html(ctx.stage_status), unsafe_allow_html=True)
        st.markdown("---")
        pdf_info = st.session_state.get("result_pdf")
        if pdf_info:
            st.download_button(
                "⬇ Download Production Readiness Report (PDF)",
                pdf_info["bytes"],
                file_name=pdf_info["name"],
                mime="application/pdf",
                type="primary",
            )
        st.markdown(ctx.final_report)
