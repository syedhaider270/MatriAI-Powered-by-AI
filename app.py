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

.inv-badge-wrap {
  display: flex;
  justify-content: center;   /* top center */
  margin: 0 0 8px;
}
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
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.inv-badge:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 18px rgba(29, 78, 216, 0.38);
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


def status_style(v):
    colors = {
        "Available": ("#dcfce7", "#166534"),
        "Partly blocked": ("#fef3c7", "#92400e"),
        "Unusable": ("#fee2e2", "#991b1b"),
        "Partial": ("#fef3c7", "#92400e"),
        "Shortage": ("#fee2e2", "#991b1b"),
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
            "handoffs": st.session_state.get("handoffs", []),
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
        if isinstance(payload.get("handoffs"), list):
            st.session_state["handoffs"] = payload["handoffs"]
        if isinstance(payload.get("doc_warn"), list):
            st.session_state["doc_warn"] = payload["doc_warn"]
    except Exception:
        pass


def accent_kpi(col, icon: str, label: str, value: str, change: str, variant: str = "green"):
    cls = "accent-kpi cyan" if variant == "cyan" else "accent-kpi"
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
            mode="gauge+number",   # number is drawn inside the gauge arc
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
        with st.container(key=key):   # the key lets the CSS style this card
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
    "handoffs": [],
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

inv_lbl = "Inventory ✓" if st.session_state["inventory"] is not None else "Inventory —"
bom_lbl = "BOM ✓" if st.session_state["bom"] is not None else "BOM —"
idx_obj = st.session_state["index"]
doc_lbl = f"Docs ({getattr(idx_obj, 'n_files', 0)}) ✓" if idx_obj is not None else "Docs —"

# Top-center badge (formerly the footer)
st.markdown(
    '<div class="inv-badge-wrap"><div class="inv-badge">'
    '<span class="inv-badge-dot"></span>Streamlit-Powered by AI-Groq-LLM'
    '</div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="inv-banner">
      <div class="inv-banner-left">
        <div style="font-size:1.55rem;">📦</div>
        <div>
          <h1>INVENTORY <span style="font-weight:500;">dashboard</span> · MatriAI</h1>
          <p>Groq LLM · Manufacturing Analytics, Traceability &amp; Document Intelligence</p>
        </div>
      </div>
      <div class="inv-banner-right">
        <div class="inv-chip">{inv_lbl}</div>
        <div class="inv-chip">{bom_lbl}</div>
        <div class="inv-chip">{doc_lbl}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Controls")
    dept_lens = st.selectbox("Department Lens", DEPARTMENTS, index=0)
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
    persist_next = st.checkbox(
        "Persist workspace locally (single-user local only)",
        value=st.session_state["persist_state"],
    )
    if persist_next != st.session_state["persist_state"]:
        st.session_state["persist_state"] = persist_next
        if persist_next:
            save_workspace_to_disk()

    st.subheader("RAG Settings")
    chunk_size = st.slider("Chunk size (chars)", 300, 3000, 1000, 100)
    overlap = st.slider("Chunk overlap", 0, 500, 150, 25)
    top_k = st.slider("Top-k chunks", 1, 15, 6)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    header_row = st.number_input("Excel header row (0 = first)", 0, 30, 0)
    ocr_ok, ocr_msg = wf.ocr_available()
    use_ocr = st.checkbox("OCR for scanned PDFs / images", value=ocr_ok, disabled=not ocr_ok)
    ocr_lang = st.text_input("OCR language code", value="eng", disabled=not ocr_ok)
    st.caption("🔎 OCR: " + (f"ready - {ocr_msg}" if ocr_ok else f"unavailable - {ocr_msg}"))
    c1, c2 = st.columns(2)
    if c1.button("🗑 Clear index", width="stretch"):
        st.session_state["index"], st.session_state["chat"] = None, []
        save_workspace_to_disk()
        st.rerun()
    rebuild = c2.button("🔁 Rebuild", width="stretch")
    if st.button("Test connection", width="stretch"):
        llm = build_llm(0.0)
        if llm is None:
            st.warning("No API key available (or offline mode is on).")
        else:
            try:
                llm.chat([{"role": "user", "content": "Reply with the word OK."}], max_tokens=20)
                st.success("Connection works.")
            except wf.LLMError as exc:
                st.error(f"Connection failed: {exc}")

tab_dash, tab_inv, tab_bom, tab_trace, tab_rag, tab_wf = st.tabs(
    [
        "📊 Dashboard",
        "📦 Inventory",
        "🧾 BOM Analysis",
        "🔗 Traceability & Handoffs",
        "📄 Documents",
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
            auto = wf.auto_map_columns(cols_no_src, wf.INV_SYNONYMS, wf.INV_FUZZY_ORDER)
            mapping = dict(auto)
            with st.expander("Column mapping", expanded=len(auto) < 6):
                opts = ["(none)"] + cols_no_src
                cols = st.columns(3)
                for i, (fld, label) in enumerate(wf.INV_LABELS.items()):
                    pre = auto.get(fld)
                    sel = cols[i % 3].selectbox(
                        label, opts, index=opts.index(pre) if pre in opts else 0, key=f"inv_map_{fld}"
                    )
                    if sel == "(none)":
                        mapping.pop(fld, None)
                    else:
                        mapping[fld] = sel
            inv, warns = wf.normalize_inventory(raw, mapping)
            st.session_state["inventory"] = ensure_inventory_schema(inv)
            st.session_state["inv_warn"] = warns
            save_workspace_to_disk()
        except wf.DataError as exc:
            st.session_state["inventory"] = None
            st.error(str(exc))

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

        max_th = float(inv["thickness"].max()) if len(inv) else 100.0
        th_range = st.slider("Thickness range (mm)", 0.0, max(max_th, 1.0), (0.0, max(max_th, 1.0)))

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
        mask &= (inv["thickness"] >= th_range[0]) & (inv["thickness"] <= th_range[1])

        filtered = inv[mask].copy()
        st.caption(f"Showing **{len(filtered)}** of **{len(inv)}** records.")

        edit_mode = st.toggle("Enable inline editing & disposition updates", value=False)
        if edit_mode:
            edited = st.data_editor(
                filtered,
                width="stretch",
                hide_index=True,
                num_rows="dynamic",
                height=340,
                key="inv_editor",
            )
            if st.button("💾 Save inventory edits", type="primary"):
                remaining = inv.drop(index=filtered.index, errors="ignore")
                merged = ensure_inventory_schema(pd.concat([remaining, edited], ignore_index=True))
                st.session_state["inventory"] = merged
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
            st.dataframe(
                show.style.map(status_style, subset=["Status"]) if "Status" in show.columns else show,
                width="stretch",
                hide_index=True,
                height=340,
            )

        d1, d2 = st.columns(2)
        d1.download_button("⬇ CSV (filtered)", filtered.to_csv(index=False), "inventory_filtered.csv", width="stretch")
        d2.download_button("⬇ Excel (filtered)", excel_bytes(filtered), "inventory_filtered.xlsx", width="stretch")

with tab_bom:
    st.subheader("Work order / BOM readiness")
    bup = st.file_uploader("BOM file (Excel / CSV)", type=["xlsx", "xlsm", "xls", "csv"], key="bom_up")
    if bup:
        try:
            raw = wf.combine_tables(to_files([bup]), int(header_row))
            cols_no_src = [c for c in raw.columns if c != "source_file"]
            auto = wf.auto_map_columns(cols_no_src, wf.BOM_SYNONYMS, wf.BOM_FUZZY_ORDER)
            with st.expander("BOM column mapping", expanded=len(auto) < 3):
                opts = ["(none)"] + cols_no_src
                mp, cols = {}, st.columns(3)
                for i, (fld, label) in enumerate(wf.BOM_LABELS.items()):
                    pre = auto.get(fld)
                    sel = cols[i % 3].selectbox(
                        label, opts, index=opts.index(pre) if pre in opts else 0, key=f"bom_map_{fld}"
                    )
                    if sel != "(none)":
                        mp[fld] = sel
            bom, warns = wf.normalize_bom(raw, mp)
            st.session_state["bom"], st.session_state["bom_warn"] = bom, warns
            save_workspace_to_disk()
        except wf.DataError as exc:
            st.session_state["bom"] = None
            st.error(str(exc))

    for w in st.session_state["bom_warn"]:
        st.warning(w)

    if st.session_state["bom"] is None:
        st.info("Upload a BOM with at least material grade and required quantity.")
    elif st.session_state["inventory"] is None:
        st.warning("Upload the inventory first (Inventory tab).")
    else:
        res = wf.analyze_bom(ensure_inventory_schema(st.session_state["inventory"]), st.session_state["bom"])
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
            width="stretch",
            hide_index=True,
            height=340,
        )
        short = res[res["Status"] != "Available"] if st_col else res.iloc[0:0]
        if len(short) == 0:
            st.caption("No shortages or partial lines found.")
        st.download_button("⬇ Shortage report (Excel)", excel_bytes(short), "shortage_report.xlsx")

with tab_trace:
    st.subheader(f"Heat/Batch Traceability & Cross-Department Handoffs · Lens: {dept_lens}")
    inv = st.session_state.get("inventory")
    idx = st.session_state.get("index")

    c_left, c_right = st.columns([1.2, 1.0], gap="medium")
    with c_left:
        st.markdown("#### 🔍 Lot-to-Document Trace Lookup")
        if inv is None or len(inv) == 0:
            st.info("Load inventory records to trace heats and grades.")
        else:
            inv_df = ensure_inventory_schema(inv)
            lot_labels = [
                f"{r.get('grade', '')} | Heat: {r.get('heat_no') or 'N/A'} | Loc: {r.get('location') or 'N/A'}"
                for _, r in inv_df.iterrows()
            ]
            chosen = st.selectbox("Select inventory lot", lot_labels)
            chosen_idx = lot_labels.index(chosen)
            row = inv_df.iloc[chosen_idx]
            st.json(
                {
                    "grade": row.get("grade"),
                    "heat_no": row.get("heat_no"),
                    "thickness_mm": float(row.get("thickness", 0.0)),
                    "dimensions": row.get("dimensions"),
                    "location": row.get("location"),
                    "usable_stock": float(row.get("usable_stock", 0.0)),
                    "reserved": float(row.get("reserved", 0.0)),
                    "pending_qc": float(row.get("pending_qc", 0.0)),
                    "qc_hold": float(row.get("qc_hold", 0.0)),
                    "rejected": float(row.get("rejected", 0.0)),
                }
            )
            if st.button("Trace MTC / Inspection Docs", type="primary"):
                if idx is None:
                    st.warning("Index technical documents in the **Documents** tab first.")
                else:
                    query = f"grade {row.get('grade', '')} heat {row.get('heat_no', '')} MTC inspection test certificate"
                    hits = idx.search(query, top_k)
                    if not hits:
                        st.info("No matching document excerpts found.")
                    for h in hits:
                        score_val = float(h.get("score", 0.0) or 0.0)
                        with st.expander(f"📄 {h.get('label', 'Document')} (score: {score_val:.3f})"):
                            st.write(h.get("text", ""))

    with c_right:
        st.markdown("#### 🤝 Department Handoff Log")
        with st.form("handoff_form", clear_on_submit=True):
            h_from = st.selectbox("From Department", DEPARTMENTS, index=DEPARTMENTS.index(dept_lens))
            h_to = st.selectbox("To Department", DEPARTMENTS, index=(DEPARTMENTS.index(dept_lens) + 1) % len(DEPARTMENTS))
            h_ref = st.text_input("Lot / Heat / WO Reference", placeholder="e.g. WO-104 / Heat H-4091")
            h_note = st.text_area("Handoff Note / Disposition Action", height=75)
            if st.form_submit_button("Post Handoff", type="primary"):
                if h_note.strip():
                    st.session_state["handoffs"].insert(
                        0,
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "from": h_from,
                            "to": h_to,
                            "ref": h_ref.strip() or "General",
                            "note": h_note.strip(),
                            "signed_off": False,
                        },
                    )
                    save_workspace_to_disk()
                    st.rerun()

        handoffs = st.session_state.get("handoffs", [])
        if not handoffs:
            st.caption("No handoff notes yet.")
        else:
            for i, h in enumerate(handoffs):
                st.markdown(f"**{h['from']} → {h['to']}** · `{h['ref']}` · *{h['timestamp']}*")
                st.write(h["note"])
                checked = st.checkbox("Signed off", value=bool(h.get("signed_off")), key=f"ho_sign_{i}")
                if checked != bool(h.get("signed_off")):
                    st.session_state["handoffs"][i]["signed_off"] = checked
                    save_workspace_to_disk()
                st.divider()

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
            save_workspace_to_disk()
            st.success(f"Indexed {len(chunks)} chunks from {st.session_state['index'].n_files} file(s).")
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")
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

with tab_dash:
    inv, bom, idx = st.session_state["inventory"], st.session_state["bom"], st.session_state["index"]

    if inv is not None:
        inv_df = ensure_inventory_schema(inv)
        k = safe_kpis(inv_df)
        total_qty = max(float(k["total_qty"]), 1.0)
        usable_qty = float(k["usable_stock"])
        reserved_qty = float(k["reserved"])
        pqc_qty = float(k["pending_qc"])
        hold_qty = float(k["qc_hold"])
        rej_qty = float(k["rejected"])

        usable_idx = round((usable_qty / total_qty) * 10.0, 2)
        readiness_ratio = round(min(1.0, usable_qty / total_qty), 2)
        qc_pct = round(((pqc_qty + hold_qty) / total_qty) * 100.0, 2)

        k1, k2, g1, g2, g3 = st.columns([1.15, 1.15, 1.0, 1.0, 1.0], gap="small")
        accent_kpi(k1, "💰", "Total Inventory", wf.fmt_num(k["total_qty"]), f"Lines: {int(k['total_lines'])}", "green")
        accent_kpi(k2, "🛒", "Usable Stock", wf.fmt_num(usable_qty), f"Rejected: {wf.fmt_num(rej_qty)}", "cyan")
        gauge_kpi(g1, "USABLE INDEX", usable_idx, 10.0, "#c084fc")
        gauge_kpi(g2, "READINESS RATIO", readiness_ratio, 1.0, "#2563eb")
        gauge_kpi(g3, "HOLD / QC %", qc_pct, 100.0, "#fbbf24", suffix="%")

        left_col, right_col = st.columns([1.85, 1.15], gap="small")

        with left_col:
            r2a, r2b = st.columns(2, gap="small")
            with r2a:
                st.markdown(
                    '<div class="viz-card"><div class="viz-title">Stock Composition by Status</div>'
                    '<div class="viz-note">Usable vs reserved, QC hold &amp; rejected lots</div>',
                    unsafe_allow_html=True,
                )
                comp_df = pd.DataFrame(
                    {
                        "Bucket": ["Usable", "Reserved", "Pending QC", "QC Hold", "Rejected"],
                        "Qty": [usable_qty, reserved_qty, pqc_qty, hold_qty, rej_qty],
                    }
                )
                fig_comp = px.bar(
                    comp_df,
                    x="Bucket",
                    y="Qty",
                    color="Bucket",
                    color_discrete_map={
                        "Usable": "#22c55e",
                        "Reserved": "#fbbf24",
                        "Pending QC": "#06b6d4",
                        "QC Hold": "#c084fc",
                        "Rejected": "#ef4444",
                    },
                )
                fig_comp.update_layout(
                    height=225,
                    margin=dict(l=6, r=6, t=6, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    showlegend=False,
                )
                st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

            with r2b:
                st.markdown(
                    '<div class="viz-card"><div class="viz-title">Stock by Storage Location</div>'
                    '<div class="viz-note">Usable vs blocked/QC quantities per bay</div>',
                    unsafe_allow_html=True,
                )
                loc_df = (
                    inv_df.groupby("location", as_index=False)[["usable_stock", "qc_hold", "pending_qc", "rejected"]]
                    .sum()
                    .sort_values("usable_stock", ascending=False)
                    .head(8)
                )
                loc_df["Blocked/QC"] = loc_df["qc_hold"] + loc_df["pending_qc"] + loc_df["rejected"]
                fig_loc = go.Figure()
                fig_loc.add_bar(x=loc_df["location"], y=loc_df["usable_stock"], name="Usable", marker_color="#22c55e")
                fig_loc.add_bar(x=loc_df["location"], y=loc_df["Blocked/QC"], name="Blocked/QC", marker_color="#f59e0b")
                fig_loc.update_layout(
                    barmode="stack",
                    height=225,
                    margin=dict(l=6, r=6, t=6, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    legend=dict(orientation="h", y=1.18, x=0, font=dict(size=9.5)),
                )
                st.plotly_chart(fig_loc, use_container_width=True, config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                '<div class="viz-card"><div class="viz-title">BOM Readiness &amp; Shortage Exposure</div>'
                '<div class="viz-note">Work-order coverage against usable inventory</div>',
                unsafe_allow_html=True,
            )
            if bom is not None and len(bom) > 0:
                bom_res = wf.analyze_bom(inv_df, bom)
                status_counts = (
                    bom_res["Status"]
                    .value_counts()
                    .reindex(["Available", "Partial", "Shortage"], fill_value=0)
                    .reset_index()
                )
                status_counts.columns = ["Status", "Lines"]
                fig_bom = px.bar(
                    status_counts,
                    x="Status",
                    y="Lines",
                    color="Status",
                    color_discrete_map={
                        "Available": "#22c55e",
                        "Partial": "#f59e0b",
                        "Shortage": "#ef4444",
                    },
                )
                fig_bom.update_layout(
                    height=180,
                    margin=dict(l=6, r=6, t=6, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    showlegend=False,
                )
                st.plotly_chart(fig_bom, use_container_width=True, config={"displayModeBar": False})
            else:
                st.caption("Upload a BOM in the **BOM Analysis** tab to track Available, Partial, and Shortage lines here.")
            st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            st.markdown(
                '<div class="viz-card"><div class="viz-title">Top 10 Grades by Stock</div>'
                '<div class="viz-note">Toggle between usable quantity and total quantity</div>',
                unsafe_allow_html=True,
            )
            metric_col = "usable_stock" if st.session_state["top_metric"] == "Usable Stock" else "total_qty"
            top_df = (
                inv_df.groupby("grade", as_index=False)[metric_col]
                .sum()
                .sort_values(metric_col, ascending=True)
                .tail(10)
            )
            fig_top = px.bar(top_df, x=metric_col, y="grade", orientation="h", color_discrete_sequence=["#22c55e"])
            fig_top.update_layout(
                height=360,
                margin=dict(l=6, r=10, t=8, b=6),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                yaxis_title="",
                xaxis_title=st.session_state["top_metric"],
            )
            st.plotly_chart(fig_top, use_container_width=True, config={"displayModeBar": False})
            t1, t2 = st.columns(2)
            if t1.button(
                "Usable Stock",
                key="btn_top_usable",
                type="primary" if st.session_state["top_metric"] == "Usable Stock" else "secondary",
                width="stretch",
            ):
                st.session_state["top_metric"] = "Usable Stock"
                st.rerun()
            if t2.button(
                "Total Qty",
                key="btn_top_total",
                type="primary" if st.session_state["top_metric"] == "Total Qty" else "secondary",
                width="stretch",
            ):
                st.session_state["top_metric"] = "Total Qty"
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        handoffs = st.session_state.get("handoffs", [])
        open_handoffs = sum(1 for h in handoffs if not h.get("signed_off"))
        doc_chunks = len(idx.chunks) if idx is not None else 0
        st.markdown(
            f"""
            <div class="ops-strip">
              <div><strong>Operational Readiness:</strong> Lens <code>{dept_lens}</code></div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <span class="ops-pill">Open Handoffs: {open_handoffs}</span>
                <span class="ops-pill">Indexed MTC/Spec Chunks: {doc_chunks}</span>
                <span class="ops-pill">QC Hold + Pending: {wf.fmt_num(hold_qty + pqc_qty)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Upload an inventory file in the **Inventory** tab to populate KPIs and charts. You can still ask questions below.")

    st.markdown(
        """
        <div class="ask-panel">
          <div class="ask-panel-hdr">
            <h3>💬 Ask Q&amp;A Assistant</h3>
            <span>Query uploaded MTCs, specs, inspection records, inventory &amp; BOM with excerpts</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c_scope, c_q1, c_q2, c_q3, c_q4 = st.columns([1.2, 1, 1, 1, 1], gap="small")
    scope = c_scope.selectbox("Scope", ["All Sources", "Documents Only", "Inventory & BOM"], label_visibility="collapsed")
    quick_prompts = [
        ("Executive Summary", "Summarize key findings across all uploaded documents and inventory."),
        ("QC Holds / Rejects", "Are there any QC holds, rejections, or non-conformances?"),
        ("Heat & Grade Check", "List heat/batch numbers, grades, and key mechanical/chemical values."),
        ("BOM Shortages", "What BOM shortages or blocked quantities need immediate action?"),
    ]
    for col_w, (lbl, full_q) in zip([c_q1, c_q2, c_q3, c_q4], quick_prompts):
        if col_w.button(lbl, key=f"inv_qp_{lbl}", width="stretch"):
            run_chat_with_progress(full_q, top_k, temperature, scope=scope)
            st.rerun()

    chat_box = st.container(height=210, border=True)
    with chat_box:
        if not st.session_state["chat"]:
            st.caption("Ask any question about your uploaded documents, inventory, or BOM.")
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
        user_q = f_in.text_input("Ask a question", placeholder="Ask anything about MTCs, specs, inventory, or BOM...", label_visibility="collapsed")
        ask_go = f_ask.form_submit_button("Ask", type="primary", width="stretch")
        clr_go = f_clr.form_submit_button("Clear", width="stretch")
        exp_go = f_dl.form_submit_button("Export Q&A", width="stretch")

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
            width="stretch",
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
    mx = st.slider("Max refinement loops", 0, 2, 2)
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
