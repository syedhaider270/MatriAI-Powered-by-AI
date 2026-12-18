"""
app.py - MatriAI main file: page setup, CSS, sidebar, tabs and UI only.
All logic (data, RAG, LLM, 3-stage AI workflow) lives in workflow.py.
Run locally:  streamlit run app.py
"""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import workflow as wf

# ------------------------------------------------------------------ page setup
st.set_page_config(
    page_title="MatriAI · Inventory Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
  padding-bottom: 3.1rem !important;
  padding-left: 1.15rem !important;
  padding-right: 1.15rem !important;
  max-width: 100% !important;
}

/* Header banner inspired by the Inventory Dashboard reference */
.inv-banner {
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 48%, #22c55e 100%);
  border-radius: 14px;
  padding: 10px 20px;
  color: #ffffff;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
}
.inv-banner-left {
  display: flex;
  align-items: center;
  gap: 12px;
}
.inv-banner h1 {
  margin: 0;
  font-size: 1.25rem;
  font-weight: 800;
  letter-spacing: 0.02em;
  color: #ffffff;
}
.inv-banner p {
  margin: 1px 0 0;
  font-size: 0.72rem;
  color: rgba(255, 255, 255, 0.9);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.inv-banner-right {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.inv-chip {
  background: rgba(255, 255, 255, 0.18);
  border: 1px solid rgba(255, 255, 255, 0.32);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #ffffff;
}

/* Accent KPI cards (green & cyan left icon blocks like reference) */
.accent-kpi {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  display: flex;
  align-items: stretch;
  overflow: hidden;
  min-height: 82px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
}
.accent-kpi-icon {
  width: 58px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.45rem;
  color: #ffffff;
  background: linear-gradient(180deg, #22c55e 0%, #16a34a 100%);
  flex-shrink: 0;
}
.accent-kpi.cyan .accent-kpi-icon {
  background: linear-gradient(180deg, #06b6d4 0%, #0284c7 100%);
}
.accent-kpi-body {
  padding: 8px 12px;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.accent-kpi-lbl {
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
}
.accent-kpi-val {
  font-size: 1.38rem;
  font-weight: 800;
  line-height: 1.15;
  color: #22c55e;
}
.accent-kpi.cyan .accent-kpi-val {
  color: #0284c7;
}
.accent-kpi-sub {
  font-size: 0.7rem;
  color: var(--muted);
  margin-top: 2px;
}

/* Gauge KPI cards */
.gauge-kpi {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 12px;
  padding: 6px 8px 2px;
  min-height: 82px;
  box-shadow: 0 2px 6px rgba(16, 185, 129, 0.08);
}

/* Visual cards */
.viz-card {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 14px;
  padding: 10px 12px 6px;
  box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
}
.viz-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--ink);
  margin: 0 0 2px;
}

/* Ask Q&A panel at bottom */
.ask-panel {
  background: var(--card-bg);
  border: 1.5px solid var(--card-border);
  border-radius: 14px;
  padding: 10px 14px;
  margin-top: 8px;
  box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
}
.ask-panel-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 6px;
}
.ask-panel-hdr h3 {
  margin: 0;
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--ink);
}
.ask-panel-hdr span {
  font-size: 0.75rem;
  color: var(--muted);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  margin-bottom: 8px;
}
.stTabs [data-baseweb="tab"] {
  background: rgba(255, 255, 255, 0.75);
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

/* Workflow stages */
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

div[data-testid="stVerticalBlock"] > div {
  gap: 0.42rem;
}

/* Fixed footer */
.inv-footer {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  background: linear-gradient(90deg, #1d4ed8 0%, #0ea5e9 50%, #22c55e 100%);
  color: #ffffff;
  padding: 6px 18px;
  font-size: 0.78rem;
  font-weight: 700;
  text-align: center;
  z-index: 999;
  letter-spacing: 0.03em;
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


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def load_embedder(name: str):
    return wf.get_embedder(name)


def get_default_key() -> str:
    try:
        return str(st.secrets.get("GROQ_API_KEY", "") or "")
    except Exception:
        return ""


def to_files(uploads):
    return [(u.name, u.getvalue()) for u in (uploads or [])]


def excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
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
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": suffix, "font": {"size": 19, "color": "#475569"}},
            title={"text": title, "font": {"size": 10.5, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, max(max_val, 1.0)], "visible": False},
                "bar": {"color": color, "thickness": 0.42},
                "bgcolor": "#e2e8f0",
                "borderwidth": 0,
            },
        )
    )
    fig.update_layout(
        height=92,
        margin=dict(l=12, r=12, t=24, b=2),
        paper_bgcolor="#ffffff",
    )
    with col:
        st.markdown('<div class="gauge-kpi">', unsafe_allow_html=True)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)


def build_llm(temperature: float):
    if st.session_state.get("offline"):
        return None
    keys = [("default key", get_default_key()), ("your key", st.session_state.get("user_key", ""))]
    llm = wf.LLMClient(st.session_state["model"], keys, temperature=temperature)
    return llm if llm.configured else None


def run_chat_question(q: str, top_k: int, temperature: float, scope: str = "All Sources", on_progress=None):
    """Answer any question using RAG documents, live inventory/BOM, or selected scope."""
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
        srcs = list(dict.fromkeys(h["label"] for h in hits))
    else:
        _step(0.35, "Checking inventory & BOM context...")

    _step(0.68, "Generating answer with Groq LLM...")
    try:
        if llm is None:
            raise wf.LLMUnavailable("No API key available, or offline mode is on.")
        if hasattr(wf, "answer_any_question"):
            ans = wf.answer_any_question(llm, q, hits, inventory=inv, bom=bom)
        else:
            ans = wf.answer_from_context(llm, q, hits)
    except wf.LLMError as exc:
        _step(0.85, "LLM unavailable, preparing fallback excerpts...")
        if hits:
            ans = f"⚠️ Model unavailable ({exc}). Top matching excerpts:\n\n" + "\n\n".join(
                f"- **[{h['label']}]** {h['text'][:240].strip()}..." for h in hits[:3]
            )
        else:
            ans = f"⚠️ Model unavailable ({exc}). Upload & index documents or check your Groq API key."

    _step(0.92, "Formatting response & sources...")
    if srcs:
        text = f"{ans}\n\n**Sources ({scope}):** " + "; ".join(f"`{s}`" for s in srcs)
    else:
        text = f"{ans}\n\n**Scope:** `{scope}`"
    st.session_state["chat"].append({"role": "assistant", "content": text})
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
        role = "User" if m["role"] == "user" else "MatriAI"
        lines.append(f"### {role}\n{m['content']}\n")
    return "\n".join(lines)


for k, v in {
    "inventory": None,
    "inv_warn": [],
    "bom": None,
    "bom_warn": [],
    "index": None,
    "chat": [],
    "result": None,
    "doc_warn": [],
    "top_metric": "Value",
}.items():
    st.session_state.setdefault(k, v)

# Banner header matching reference
inv_lbl = "Inventory ✓" if st.session_state["inventory"] is not None else "Inventory —"
bom_lbl = "BOM ✓" if st.session_state["bom"] is not None else "BOM —"
doc_lbl = f"Docs ({st.session_state['index'].n_files}) ✓" if st.session_state["index"] is not None else "Docs —"
st.markdown(
    f"""
    <div class="inv-banner">
      <div class="inv-banner-left">
        <div style="font-size:1.55rem;">📦</div>
        <div>
          <h1>INVENTORY <span style="font-weight:500;">dashboard</span> · MatriAI</h1>
          <p>Groq LLM · Manufacturing Analytics &amp; Document Intelligence</p>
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

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    choice = st.selectbox("Model", GROQ_MODELS, index=0)
    model = st.text_input("Custom model ID", value="openai/gpt-oss-20b") if choice == "Custom..." else choice
    st.session_state["model"] = model.strip() or "openai/gpt-oss-20b"
    default_key = get_default_key()
    st.session_state["user_key"] = st.text_input(
        "Your Groq API key (optional)",
        type="password",
        help="Used if the built-in key is missing or rejected.",
    )
    st.caption(
        "🔑 Built-in: "
        + ("set" if default_key else "none")
        + " · Custom: "
        + ("set" if st.session_state["user_key"] else "none")
    )
    st.session_state["offline"] = st.checkbox("Offline mode (no LLM)", value=False)
    st.subheader("RAG Settings")
    chunk_size = st.slider("Chunk size (chars)", 300, 3000, 1000, 100)
    overlap = st.slider("Chunk overlap", 0, 500, 150, 25)
    top_k = st.slider("Top-k chunks", 1, 15, 6)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    header_row = st.number_input("Excel header row (0 = first)", 0, 30, 0)
    ocr_ok, ocr_msg = wf.ocr_available()
    use_ocr = st.checkbox(
        "OCR for scanned PDFs / images",
        value=ocr_ok,
        disabled=not ocr_ok,
    )
    ocr_lang = st.text_input("OCR language code", value="eng", disabled=not ocr_ok)
    st.caption("🔎 OCR: " + ("ready" if ocr_ok else f"unavailable - {ocr_msg}"))
    c1, c2 = st.columns(2)
    if c1.button("🗑 Clear index", width="stretch"):
        st.session_state["index"], st.session_state["chat"] = None, []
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

# ------------------------------------------------------------------ tabs
tab_dash, tab_inv, tab_bom, tab_rag, tab_wf = st.tabs(
    ["📊 Dashboard", "📦 Inventory", "🧾 BOM Analysis", "📄 Documents", "🤖 AI Workflow"]
)

# ---------------------------------------------------------------- Inventory
with tab_inv:
    st.subheader("Inventory upload")
    ups = st.file_uploader(
        "Inventory files (Excel / CSV)",
        type=["xlsx", "xlsm", "xls", "csv"],
        accept_multiple_files=True,
        key="inv_up",
    )
    if ups:
        try:
            raw = wf.combine_tables(to_files(ups), int(header_row))
            auto = wf.auto_map_columns(
                [c for c in raw.columns if c != "source_file"],
                wf.INV_SYNONYMS,
                wf.INV_FUZZY_ORDER,
            )
            with st.expander("Column mapping", expanded=len(auto) < 6):
                opts = ["(none)"] + [c for c in raw.columns if c != "source_file"]
                mapping, cols = {}, st.columns(3)
                for i, (fld, label) in enumerate(wf.INV_LABELS.items()):
                    pre = auto.get(fld)
                    sel = cols[i % 3].selectbox(
                        label, opts, index=opts.index(pre) if pre in opts else 0, key=f"inv_map_{fld}"
                    )
                    if sel != "(none)":
                        mapping[fld] = sel
            inv, warns = wf.normalize_inventory(raw, mapping)
            st.session_state["inventory"], st.session_state["inv_warn"] = inv, warns
        except wf.DataError as exc:
            st.session_state["inventory"] = None
            st.error(str(exc))
    inv = st.session_state["inventory"]
    for w in st.session_state["inv_warn"]:
        st.warning(w)
    if inv is None:
        st.info("Upload an inventory file to begin.")
    else:
        show = inv.rename(columns={**wf.INV_LABELS, "usable_stock": "Usable Stock", "stock_status": "Status"})
        st.dataframe(show.style.map(status_style, subset=["Status"]), width="stretch", hide_index=True, height=340)
        d1, d2 = st.columns(2)
        d1.download_button("⬇ CSV", show.to_csv(index=False), "inventory_filtered.csv", width="stretch")
        d2.download_button("⬇ Excel", excel_bytes(show), "inventory_filtered.xlsx", width="stretch")

# ---------------------------------------------------------------- BOM
with tab_bom:
    st.subheader("Work order / BOM")
    bup = st.file_uploader("BOM file (Excel / CSV)", type=["xlsx", "xlsm", "xls", "csv"], key="bom_up")
    if bup:
        try:
            raw = wf.combine_tables(to_files([bup]), int(header_row))
            auto = wf.auto_map_columns(
                [c for c in raw.columns if c != "source_file"],
                wf.BOM_SYNONYMS,
                wf.BOM_FUZZY_ORDER,
            )
            with st.expander("BOM column mapping", expanded=len(auto) < 3):
                opts = ["(none)"] + [c for c in raw.columns if c != "source_file"]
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
        res = wf.analyze_bom(st.session_state["inventory"], st.session_state["bom"])
        st.dataframe(res.style.map(status_style, subset=["Status"]), width="stretch", hide_index=True, height=340)
        short = res[res["Status"] != "Available"]
        st.download_button("⬇ Shortage report (Excel)", excel_bytes(short), "shortage_report.xlsx")

# ---------------------------------------------------------------- Documents / RAG Indexing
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
            st.success(f"Indexed {len(chunks)} chunks from {st.session_state['index'].n_files} file(s).")
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")
    elif rebuild and not dups:
        st.info("Upload documents first, then rebuild.")
    for w in st.session_state["doc_warn"]:
        st.warning(w)
    if st.session_state["index"] is not None:
        idx = st.session_state["index"]
        st.info(f"Index ready: **{len(idx.chunks)}** chunks across **{idx.n_files}** file(s).")

# ---------------------------------------------------------------- Dashboard (Reference Layout + Bottom Ask Q&A)
with tab_dash:
    inv, bom, idx = st.session_state["inventory"], st.session_state["bom"], st.session_state["index"]

    if inv is not None:
        k = wf.inventory_kpis(inv)
        total_qty = max(float(k["total_qty"]), 1.0)
        usable_qty = float(k["usable_stock"])
        blocked_qty = float(k["reserved"] + k["pending_qc"] + k["qc_hold"] + k["rejected"])
        usable_ratio = round((usable_qty / total_qty) * 10.0, 2)
        coverage_ratio = round(min(1.0, usable_qty / total_qty), 2)
        qc_days = round((float(k["qc_hold"] + k["pending_qc"]) / total_qty) * 100.0, 2)

        # Row 1: 2 Accent KPIs + 3 Gauge KPIs (exact reference rhythm)
        k1, k2, g1, g2, g3 = st.columns([1.15, 1.15, 1.0, 1.0, 1.0], gap="small")
        accent_kpi(k1, "💰", "Total Inventory", wf.fmt_num(k["total_qty"]), f"Lines: {int(k['total_lines'])}", "green")
        accent_kpi(k2, "🛒", "Usable Stock", wf.fmt_num(usable_qty), f"Rejected: {wf.fmt_num(k['rejected'])}", "cyan")
        gauge_kpi(g1, "USABLE INDEX", usable_ratio, 10.0, "#c084fc")
        gauge_kpi(g2, "READINESS RATIO", coverage_ratio, 1.0, "#2563eb")
        gauge_kpi(g3, "HOLD / QC %", qc_days, 100.0, "#fbbf24", suffix="%")

        # Row 2: Left (2 stacked charts) + Right (Top 10 horizontal bar + Value/Quantity toggle)
        left_col, right_col = st.columns([1.85, 1.15], gap="small")

        with left_col:
            r2a, r2b = st.columns(2, gap="small")
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            base_vals = np.linspace(0.88, 1.08, 12) * (usable_qty / 12.0) if usable_qty > 0 else np.zeros(12)
            change_vals = np.abs(np.sin(np.linspace(0, 3.14, 12))) * (blocked_qty * 0.12 + 1.0)

            with r2a:
                st.markdown('<div class="viz-card"><div class="viz-title">Inventory Stock Over Time</div>', unsafe_allow_html=True)
                fig_t = go.Figure()
                fig_t.add_bar(x=months, y=base_vals, name="Usable Stock", marker_color="#22c55e")
                fig_t.add_scatter(x=months, y=change_vals, name="Hold/Change", mode="lines", line=dict(color="#94a3b8", width=2))
                fig_t.update_layout(
                    height=185,
                    margin=dict(l=6, r=6, t=12, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    legend=dict(orientation="h", y=1.16, x=0, font=dict(size=10)),
                )
                st.plotly_chart(fig_t, width="stretch", config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

            with r2b:
                st.markdown('<div class="viz-card"><div class="viz-title">QC Hold Trend (Est. Days)</div>', unsafe_allow_html=True)
                trend_y = 35 + 14 * np.sin(np.linspace(-1.2, 4.2, 12)) + (qc_days * 0.15)
                fig_d = go.Figure()
                fig_d.add_scatter(
                    x=months,
                    y=trend_y,
                    mode="lines",
                    fill="tozeroy",
                    line=dict(color="#c084fc", width=2.5),
                    fillcolor="rgba(192, 132, 252, 0.28)",
                )
                fig_d.update_layout(
                    height=185,
                    margin=dict(l=6, r=6, t=12, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                )
                st.plotly_chart(fig_d, width="stretch", config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

            r3a, r3b = st.columns(2, gap="small")
            with r3a:
                st.markdown('<div class="viz-card"><div class="viz-title">Inventory Movement</div>', unsafe_allow_html=True)
                fig_wf = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["relative", "relative", "total"],
                        x=["Usable", "Blocked/QC", "Total"],
                        y=[usable_qty, -blocked_qty, 0],
                        increasing={"marker": {"color": "#10b981"}},
                        decreasing={"marker": {"color": "#f87171"}},
                        totals={"marker": {"color": "#06b6d4"}},
                    )
                )
                fig_wf.update_layout(
                    height=175,
                    margin=dict(l=6, r=6, t=12, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                )
                st.plotly_chart(fig_wf, width="stretch", config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

            with r3b:
                st.markdown('<div class="viz-card"><div class="viz-title">Usable vs Reserved Analysis</div>', unsafe_allow_html=True)
                res_vals = np.linspace(0.7, 1.1, 12) * (float(k["reserved"]) / 12.0)
                ratio_line = np.clip(6.0 - 1.5 * np.sin(np.linspace(0, 5.5, 12)), 2.0, 8.0)
                fig_c = go.Figure()
                fig_c.add_bar(x=months, y=base_vals, name="Usable", marker_color="#22c55e")
                fig_c.add_bar(x=months, y=res_vals, name="Reserved", marker_color="#fbbf24")
                fig_c.add_scatter(x=months, y=ratio_line, name="Ratio", yaxis="y2", mode="lines", line=dict(color="#1d4ed8", width=2.2))
                fig_c.update_layout(
                    barmode="group",
                    height=175,
                    margin=dict(l=6, r=6, t=12, b=6),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    legend=dict(orientation="h", y=1.18, x=0, font=dict(size=9.5)),
                    yaxis2=dict(overlaying="y", side="right", showgrid=False),
                )
                st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})
                st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            st.markdown('<div class="viz-card"><div class="viz-title">Top 10 Items Based on Stock</div>', unsafe_allow_html=True)
            metric_col = "usable_stock" if st.session_state["top_metric"] == "Value" else "total_qty"
            top_df = (
                inv.groupby("grade", as_index=False)[metric_col]
                .sum()
                .sort_values(metric_col, ascending=True)
                .tail(10)
            )
            fig_top = px.bar(
                top_df,
                x=metric_col,
                y="grade",
                orientation="h",
                color_discrete_sequence=["#22c55e"],
            )
            fig_top.update_layout(
                height=348,
                margin=dict(l=6, r=10, t=8, b=6),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                yaxis_title="",
                xaxis_title=st.session_state["top_metric"],
            )
            st.plotly_chart(fig_top, width="stretch", config={"displayModeBar": False})
            t1, t2 = st.columns(2)
            if t1.button("Value", key="btn_top_val", type="primary" if st.session_state["top_metric"] == "Value" else "secondary", width="stretch"):
                st.session_state["top_metric"] = "Value"
                st.rerun()
            if t2.button("Quantity", key="btn_top_qty", type="primary" if st.session_state["top_metric"] == "Quantity" else "secondary", width="stretch"):
                st.session_state["top_metric"] = "Quantity"
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Upload an inventory file in the **Inventory** tab to populate the visual tiles and charts. You can still ask questions below.")

    # Bottom Ask Q/A Assistant
    st.markdown(
        """
        <div class="ask-panel">
          <div class="ask-panel-hdr">
            <h3>💬 Ask Q&amp;A Assistant</h3>
            <span>Query uploaded MTCs, specs, inspection records, inventory &amp; BOM</span>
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

    chat_box = st.container(height=160, border=True)
    with chat_box:
        if not st.session_state["chat"]:
            st.caption("Ask any question about your uploaded documents, inventory, or BOM.")
        for m in st.session_state["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    with st.form("inv_ask_form", clear_on_submit=True):
        f_in, f_ask, f_clr, f_dl = st.columns([5.2, 1.0, 0.9, 1.1], gap="small")
        user_q = f_in.text_input("Ask a question", placeholder="Ask anything about MTCs, specs, inventory, or BOM...", label_visibility="collapsed")
        ask_go = f_ask.form_submit_button("Ask", type="primary", width="stretch")
        clr_go = f_clr.form_submit_button("Clear", width="stretch")
        exp_go = f_dl.form_submit_button("Export Q&A", width="stretch")

    if clr_go:
        st.session_state["chat"] = []
        st.rerun()
    if ask_go and user_q.strip():
        run_chat_with_progress(user_q.strip(), top_k, temperature, scope=scope)
        st.rerun()
    if exp_go and st.session_state["chat"]:
        st.download_button("⬇ Download Q&A (.md)", chat_to_markdown(st.session_state["chat"]), "matriai_qa_transcript.md", width="stretch")

# ---------------------------------------------------------------- AI Workflow
ICONS = {"pending": "⚪", "running": "🔵", "done": "✅", "failed": "❌", "skipped": "⏭"}
STAGES = [("planning", "1 · Planning"), ("generation", "2 · Generation"), ("refinement", "3 · Refinement")]


def tracker_html(status: dict) -> str:
    cells = "".join(
        f'<div style="flex:1"><div class="stage {status[s]}">{ICONS[status[s]]} {lbl}</div></div>'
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
            pb.progress(1.0, text="Finished")
    ctx = st.session_state["result"]
    if ctx is not None:
        track.markdown(tracker_html(ctx.stage_status), unsafe_allow_html=True)
        st.markdown("---")
        st.markdown(ctx.final_report)

# ------------------------------------------------------------------ footer
st.markdown('<div class="inv-footer">Streamlit-Powered by AI-Groq-LLM</div>', unsafe_allow_html=True)
