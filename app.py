"""
app.py - MatriAI main file: page setup, CSS, sidebar, tabs and UI only.
All logic (data, RAG, LLM, 3-stage AI workflow) lives in workflow.py.
Run locally:  streamlit run app.py
"""
import io

import pandas as pd
import plotly.express as px
import streamlit as st

import workflow as wf

# ------------------------------------------------------------------ page setup
st.set_page_config(
    page_title="MatriAI · Power BI Style Analytics",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Segoe+UI:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --pbi-canvas: #eaecef;
  --pbi-card: #ffffff;
  --pbi-border: #d9dce2;
  --pbi-navy: #111827;
  --pbi-blue: #118dff;
  --pbi-teal: #12239e;
  --pbi-gold: #f2c811;
  --pbi-green: #107c10;
  --pbi-amber: #d83b01;
  --pbi-red: #a80000;
  --pbi-ink: #1f2328;
  --pbi-muted: #57606a;
}

html, body, [class*="css"] {
  font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--pbi-ink);
}

.stApp {
  background-color: var(--pbi-canvas);
}

/* Compact outer padding so entire dashboard + Ask Q&A fits cleanly at 100% zoom */
.block-container {
  padding-top: 0.75rem !important;
  padding-bottom: 3.2rem !important;
  padding-left: 1.2rem !important;
  padding-right: 1.2rem !important;
  max-width: 100% !important;
}

/* Power BI top report bar */
.pbi-topbar {
  background: linear-gradient(90deg, #1b2230 0%, #253147 65%, #1e3a5f 100%);
  border-bottom: 3px solid var(--pbi-gold);
  border-radius: 6px;
  padding: 10px 18px;
  color: #ffffff;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  box-shadow: 0 2px 6px rgba(17, 24, 39, 0.14);
}
.pbi-topbar h1 {
  margin: 0;
  font-size: 1.22rem;
  font-weight: 700;
  color: #ffffff;
  letter-spacing: -0.01em;
}
.pbi-topbar p {
  margin: 1px 0 0;
  font-size: 0.76rem;
  color: #cbd5e1;
}
.pbi-pills {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.pbi-pill {
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 4px;
  padding: 3px 9px;
  font-size: 0.72rem;
  font-weight: 600;
  color: #f8fafc;
}
.pbi-pill.gold {
  background: rgba(242, 200, 17, 0.18);
  border-color: rgba(242, 200, 17, 0.55);
  color: #fde68a;
}

/* Power BI KPI tiles */
.pbi-kpi {
  background: var(--pbi-card);
  border: 1px solid var(--pbi-border);
  border-left: 4px solid var(--pbi-blue);
  border-radius: 4px;
  padding: 8px 12px;
  box-shadow: 0 1px 2px rgba(17, 24, 39, 0.06);
}
.pbi-kpi .l {
  font-size: 0.68rem;
  font-weight: 700;
  color: var(--pbi-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.pbi-kpi .v {
  font-size: 1.26rem;
  font-weight: 700;
  color: var(--pbi-navy);
  line-height: 1.18;
  margin-top: 2px;
}
.pbi-kpi .s {
  font-size: 0.68rem;
  color: var(--pbi-muted);
  margin-top: 1px;
}
.pbi-kpi.c2 { border-left-color: var(--pbi-amber); }
.pbi-kpi.c3 { border-left-color: var(--pbi-red); }
.pbi-kpi.c4 { border-left-color: var(--pbi-green); }

/* Power BI visual container header */
.pbi-card-hdr {
  background: var(--pbi-card);
  border: 1px solid var(--pbi-border);
  border-bottom: none;
  border-radius: 4px 4px 0 0;
  padding: 6px 12px;
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--pbi-navy);
  display: flex;
  justify-content: space-between;
  align-items: center;
}

/* Ask Q&A panel at bottom of Dashboard */
.ask-panel {
  background: var(--pbi-card);
  border: 1px solid var(--pbi-border);
  border-top: 3px solid var(--pbi-blue);
  border-radius: 6px;
  padding: 10px 14px 8px;
  margin-top: 8px;
  box-shadow: 0 2px 5px rgba(17, 24, 39, 0.06);
}
.ask-panel-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 6px;
}
.ask-panel-title h3 {
  margin: 0;
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--pbi-navy);
}
.ask-panel-title span {
  font-size: 0.74rem;
  color: var(--pbi-muted);
}

/* Workflow stage tracker */
.stage {
  background: var(--pbi-card);
  border: 1px solid var(--pbi-border);
  border-top: 3px solid #cbd5e1;
  border-radius: 4px;
  padding: 8px 10px;
  text-align: center;
  font-size: 0.82rem;
  font-weight: 600;
}
.stage.running { border-top-color: var(--pbi-blue); }
.stage.done { border-top-color: var(--pbi-green); }
.stage.failed { border-top-color: var(--pbi-red); }
.stage.skipped { border-top-color: #94a3b8; opacity: 0.75; }

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  background: #dfe3e8;
  padding: 4px 6px 0;
  border-radius: 6px 6px 0 0;
  margin-bottom: 8px;
}
.stTabs [data-baseweb="tab"] {
  font-weight: 600;
  font-size: 0.82rem;
  padding: 5px 12px;
  border-radius: 4px 4px 0 0;
  background: rgba(255, 255, 255, 0.55);
}
.stTabs [aria-selected="true"] {
  background: var(--pbi-card) !important;
  color: var(--pbi-navy) !important;
  border-top: 2px solid var(--pbi-gold) !important;
}

div[data-testid="stVerticalBlock"] > div {
  gap: 0.42rem;
}
div[data-testid="stChatMessage"] {
  padding: 0.42rem 0.65rem;
  border-radius: 4px;
  font-size: 0.82rem;
  margin-bottom: 0.25rem;
}

/* Fixed Power BI-style footer */
.pbi-footer {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  background: #1b2230;
  color: #e2e8f0;
  border-top: 2px solid var(--pbi-gold);
  padding: 6px 18px;
  font-size: 0.76rem;
  font-weight: 600;
  text-align: center;
  z-index: 999;
  letter-spacing: 0.02em;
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


def kpi(col, label, value, sub="", cls=""):
    sub_html = f'<div class="s">{sub}</div>' if sub else ""
    col.markdown(
        f'<div class="pbi-kpi {cls}"><div class="l">{label}</div><div class="v">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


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


def pbi_chart(fig, height=195):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=26, b=8),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#fafbfc",
        font=dict(family="Inter, Segoe UI, sans-serif", size=10.5, color="#1f2328"),
        title=dict(font=dict(size=11.5, color="#111827"), x=0.01, y=0.96),
        legend=dict(
            font=dict(size=9.5),
            orientation="h",
            yanchor="bottom",
            y=-0.28,
            xanchor="center",
            x=0.5,
        ),
    )
    fig.update_xaxes(tickfont=dict(size=9.5), title_font=dict(size=10), gridcolor="#eef0f3")
    fig.update_yaxes(tickfont=dict(size=9.5), title_font=dict(size=10), gridcolor="#eef0f3")
    return fig


def build_llm(temperature: float):
    if st.session_state.get("offline"):
        return None
    keys = [("default key", get_default_key()), ("your key", st.session_state.get("user_key", ""))]
    llm = wf.LLMClient(st.session_state["model"], keys, temperature=temperature)
    return llm if llm.configured else None


def run_chat_question(q: str, top_k: int, temperature: float, scope: str = "All Sources"):
    """Answer any question using RAG documents, live inventory/BOM, or selected scope."""
    st.session_state["chat"].append({"role": "user", "content": q})
    index = st.session_state.get("index")
    inv = st.session_state.get("inventory") if scope in ("All Sources", "Inventory & BOM") else None
    bom = st.session_state.get("bom") if scope in ("All Sources", "Inventory & BOM") else None
    llm = build_llm(temperature)

    hits, srcs = [], []
    if index is not None and scope in ("All Sources", "Documents Only"):
        hits = index.search(q, top_k)
        srcs = list(dict.fromkeys(h["label"] for h in hits))

    try:
        if llm is None:
            raise wf.LLMUnavailable("No API key available, or offline mode is on.")
        if hasattr(wf, "answer_any_question"):
            ans = wf.answer_any_question(llm, q, hits, inventory=inv, bom=bom)
        else:
            ans = wf.answer_from_context(llm, q, hits)
    except wf.LLMError as exc:
        if hits:
            ans = f"⚠️ Model unavailable ({exc}). Top matching excerpts:\n\n" + "\n\n".join(
                f"- **[{h['label']}]** {h['text'][:240].strip()}..." for h in hits[:3]
            )
        else:
            ans = f"⚠️ Model unavailable ({exc}). Upload & index documents or check your Groq API key."

    if srcs:
        text = f"{ans}\n\n**Sources ({scope}):** " + "; ".join(f"`{s}`" for s in srcs)
    else:
        text = f"{ans}\n\n**Scope:** `{scope}`"
    st.session_state["chat"].append({"role": "assistant", "content": text})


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
}.items():
    st.session_state.setdefault(k, v)

# Top Power BI Report Header
inv_ready = "Inventory ✓" if st.session_state["inventory"] is not None else "Inventory —"
bom_ready = "BOM ✓" if st.session_state["bom"] is not None else "BOM —"
doc_ready = f"Docs ({st.session_state['index'].n_files}) ✓" if st.session_state["index"] is not None else "Docs —"
st.markdown(
    f"""
    <div class="pbi-topbar">
      <div>
        <h1>🏭 MatriAI · Executive Analytics Report</h1>
        <p>Power BI-Style Manufacturing Intelligence · Inventory, BOM Readiness &amp; Document Q&amp;A</p>
      </div>
      <div class="pbi-pills">
        <div class="pbi-pill gold">Groq LLM</div>
        <div class="pbi-pill">{inv_ready}</div>
        <div class="pbi-pill">{bom_ready}</div>
        <div class="pbi-pill">{doc_ready}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Report Controls")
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
    st.subheader("RAG & Retrieval")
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
        help="Reads pages without a text layer. Slower; verify critical values.",
    )
    ocr_lang = st.text_input(
        "OCR language code",
        value="eng",
        disabled=not ocr_ok,
        help="Tesseract code, e.g. eng or eng+urd.",
    )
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
            with st.expander("Column mapping (fix if a column was matched wrongly)", expanded=len(auto) < 6):
                opts = ["(none)"] + [c for c in raw.columns if c != "source_file"]
                mapping, cols = {}, st.columns(3)
                for i, (fld, label) in enumerate(wf.INV_LABELS.items()):
                    pre = auto.get(fld)
                    sel = cols[i % 3].selectbox(
                        label,
                        opts,
                        index=opts.index(pre) if pre in opts else 0,
                        key=f"inv_map_{fld}",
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
        st.info(
            "Upload an inventory file to begin. Required: material grade and total quantity; "
            "thickness, dimensions, heat no, reserved / QC / rejected quantities and location are optional."
        )
    else:
        st.caption("Usable Stock = Total − Reserved − Pending QC − QC Hold − Rejected (calculated in pandas).")
        f1, f2, f3, f4 = st.columns(4)
        grades = f1.multiselect("Material grade", sorted(inv["grade"].unique()))
        locs = f2.multiselect("Location", sorted(inv["location"].unique()))
        heat = f3.text_input("Heat / batch contains")
        dims = f4.text_input("Dimensions contains")
        g1, g2, g3 = st.columns(3)
        if inv["thickness"].notna().any():
            tmin, tmax = float(inv["thickness"].min()), float(inv["thickness"].max())
            thk = g1.slider("Thickness", tmin, tmax, (tmin, tmax)) if tmin < tmax else (tmin, tmax)
        else:
            thk = None
        min_usable = g2.number_input("Min usable qty", 0.0, value=0.0)
        status_f = g3.multiselect("Status", ["Available", "Partly blocked", "Unusable"])
        view = inv.copy()
        if grades:
            view = view[view["grade"].isin(grades)]
        if locs:
            view = view[view["location"].isin(locs)]
        if heat:
            view = view[view["heat_no"].str.contains(heat, case=False, na=False)]
        if dims:
            view = view[view["dimensions"].str.contains(dims, case=False, na=False)]
        if thk is not None and inv["thickness"].notna().any():
            view = view[view["thickness"].isna() | view["thickness"].between(*thk)]
        view = view[view["usable_stock"] >= min_usable]
        if status_f:
            view = view[view["stock_status"].isin(status_f)]
        show = view.rename(columns={**wf.INV_LABELS, "usable_stock": "Usable Stock", "stock_status": "Status"})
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
                        label,
                        opts,
                        index=opts.index(pre) if pre in opts else 0,
                        key=f"bom_map_{fld}",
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
        st.warning("Upload the inventory first (Inventory tab) to compare the BOM against usable stock.")
    else:
        res = wf.analyze_bom(st.session_state["inventory"], st.session_state["bom"])
        cnt = res["Status"].value_counts()
        a, b, c, d = st.columns(4)
        kpi(a, "BOM lines", len(res))
        kpi(b, "Available", int(cnt.get("Available", 0)), cls="c4")
        kpi(c, "Partial", int(cnt.get("Partial", 0)), cls="c2")
        kpi(d, "Shortage", int(cnt.get("Shortage", 0)), cls="c3")
        st.dataframe(res.style.map(status_style, subset=["Status"]), width="stretch", hide_index=True, height=340)
        short = res[res["Status"] != "Available"]
        st.download_button("⬇ Shortage report (Excel)", excel_bytes(short), "shortage_report.xlsx")

# ---------------------------------------------------------------- Documents / RAG Indexing
with tab_rag:
    st.subheader("Upload & index documents")
    st.caption("Upload MTCs, specs, inspection records, BOMs or scanned images. Ask any question in the **Dashboard** Q&A panel.")
    dups = st.file_uploader(
        "MTCs, specs, inspection records (PDF / Excel / CSV / scanned images)",
        type=["pdf", "xlsx", "xlsm", "xls", "csv", "png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files=True,
        key="doc_up",
    )
    if dups and (st.button("Build index", type="primary") or rebuild):
        with st.status("Extracting text (scanned pages use OCR and take longer)...", expanded=True) as xs:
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
        except wf.DataError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")
    elif rebuild and not dups:
        st.info("Upload documents first, then rebuild.")
    for w in st.session_state["doc_warn"]:
        st.warning(w)
    if st.session_state["index"] is not None:
        idx = st.session_state["index"]
        st.info(f"Index ready: **{len(idx.chunks)}** chunks across **{idx.n_files}** file(s).")

# ---------------------------------------------------------------- Dashboard (Power BI Layout + Bottom Ask Q&A)
with tab_dash:
    inv, bom, idx = st.session_state["inventory"], st.session_state["bom"], st.session_state["index"]

    # 1. KPI Strip
    if inv is not None:
        k = wf.inventory_kpis(inv)
        n_short = int((wf.analyze_bom(inv, bom)["Status"] != "Available").sum()) if bom is not None else 0
        usable_pct = f"{(k['usable_stock'] / k['total_qty'] * 100):.1f}% of total" if k["total_qty"] > 0 else "0%"
        kcols = st.columns(6)
        kpi(kcols[0], "Material Lines", int(k["total_lines"]), "Active batches")
        kpi(kcols[1], "Usable Stock", wf.fmt_num(k["usable_stock"]), usable_pct, "c4")
        kpi(kcols[2], "QC Hold", wf.fmt_num(k["qc_hold"]), "Pending release", "c2")
        kpi(kcols[3], "Rejected", wf.fmt_num(k["rejected"]), "Non-conforming", "c3")
        kpi(kcols[4], "Short BOM Lines", n_short, "Needs action", "c3" if n_short else "c4")
        kpi(kcols[5], "Indexed Chunks", len(idx.chunks) if idx else 0, f"{idx.n_files} file(s)" if idx else "No docs")

        # 2. Power BI 3-Visual Row (sized for 100% zoom)
        v1, v2, v3 = st.columns([1.25, 0.9, 1.15], gap="small")

        with v1:
            by_grade = (
                inv.groupby("grade", as_index=False)["usable_stock"]
                .sum()
                .sort_values("usable_stock", ascending=False)
                .head(8)
            )
            fig_grade = px.bar(
                by_grade,
                x="usable_stock",
                y="grade",
                orientation="h",
                title="Usable Stock by Grade (Top 8)",
                color_discrete_sequence=["#118dff"],
            )
            fig_grade.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(pbi_chart(fig_grade, height=205), width="stretch", config={"displayModeBar": False})

        with v2:
            split = pd.DataFrame({
                "Status": ["Usable", "Reserved", "Pending QC", "QC Hold", "Rejected"],
                "Qty": [k["usable_stock"], k["reserved"], k["pending_qc"], k["qc_hold"], k["rejected"]],
            })
            fig_pie = px.pie(
                split,
                names="Status",
                values="Qty",
                hole=0.56,
                title="Stock Disposition",
                color_discrete_sequence=["#107c10", "#118dff", "#f2c811", "#d83b01", "#a80000"],
            )
            st.plotly_chart(pbi_chart(fig_pie, height=205), width="stretch", config={"displayModeBar": False})

        with v3:
            loc = (
                inv.assign(location=inv["location"].replace("", "(unspecified)"))
                .groupby("location", as_index=False)["usable_stock"]
                .sum()
                .sort_values("usable_stock", ascending=False)
                .head(8)
            )
            fig_loc = px.bar(
                loc,
                x="location",
                y="usable_stock",
                title="Usable Stock by Location (Top 8)",
                color_discrete_sequence=["#12239e"],
            )
            st.plotly_chart(pbi_chart(fig_loc, height=205), width="stretch", config={"displayModeBar": False})
    else:
        kcols = st.columns(3)
        kpi(kcols[0], "Inventory", "Not loaded", "Upload in Inventory tab", "c2")
        kpi(kcols[1], "BOM", "Loaded" if bom is not None else "Not loaded", "Upload in BOM tab", "c4" if bom is not None else "c2")
        kpi(kcols[2], "Indexed Chunks", len(idx.chunks) if idx else 0, f"{idx.n_files} file(s)" if idx else "Upload in Documents tab", "c4" if idx else "")

    # 3. User-Friendly Ask Q/A Interface at the Bottom of Dashboard
    st.markdown(
        """
        <div class="ask-panel">
          <div class="ask-panel-title">
            <h3>💬 Ask Q&amp;A Assistant</h3>
            <span>Ask any question across uploaded MTCs, specs, inspection records, inventory &amp; BOM</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_scope, c_q1, c_q2, c_q3, c_q4 = st.columns([1.2, 1, 1, 1, 1], gap="small")
    scope = c_scope.selectbox(
        "Answer scope",
        ["All Sources", "Documents Only", "Inventory & BOM"],
        label_visibility="collapsed",
        help="Choose which uploaded sources to query.",
    )
    quick_prompts = [
        ("Executive Summary", "Summarize key findings across all uploaded documents and inventory."),
        ("QC Holds / Rejects", "Are there any QC holds, rejections, or non-conformances?"),
        ("Heat & Grade Check", "List heat/batch numbers, grades, and key mechanical/chemical values."),
        ("BOM Shortages", "What BOM shortages or blocked quantities need immediate action?"),
    ]
    for col_widget, (btn_label, full_q) in zip([c_q1, c_q2, c_q3, c_q4], quick_prompts):
        if col_widget.button(btn_label, key=f"pbi_qp_{btn_label}", width="stretch"):
            with st.spinner("Searching & answering..."):
                run_chat_question(full_q, top_k, temperature, scope=scope)
            st.rerun()

    chat_box = st.container(height=175, border=True)
    with chat_box:
        if not st.session_state["chat"]:
            st.caption("Ask anything about your uploaded documents, inventory, or BOM — e.g. chemistry, yield strength, heat numbers, shortages, or comparisons.")
        for m in st.session_state["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    with st.form("pbi_ask_form", clear_on_submit=True):
        f_in, f_ask, f_clr, f_dl = st.columns([5.2, 1.0, 0.9, 1.1], gap="small")
        user_q = f_in.text_input(
            "Ask a question",
            placeholder="Ask any question about uploaded documents, MTCs, inventory, or BOM...",
            label_visibility="collapsed",
        )
        ask_go = f_ask.form_submit_button("Ask", type="primary", width="stretch")
        clr_go = f_clr.form_submit_button("Clear", width="stretch")
        exp_go = f_dl.form_submit_button("Export Q&A", width="stretch")

    if clr_go:
        st.session_state["chat"] = []
        st.rerun()
    if ask_go and user_q.strip():
        with st.spinner("Searching & answering..."):
            run_chat_question(user_q.strip(), top_k, temperature, scope=scope)
        st.rerun()
    if exp_go and st.session_state["chat"]:
        st.download_button(
            "⬇ Download Q&A (.md)",
            chat_to_markdown(st.session_state["chat"]),
            "matriai_qa_transcript.md",
            width="stretch",
        )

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
    st.caption("Planning → Content generation → Refinement. Quantities come from pandas; the model only plans, retrieves, writes and reviews.")
    r1, r2, r3 = st.columns(3)
    r1.markdown(("✅" if st.session_state["inventory"] is not None else "⚠️") + " Inventory")
    r2.markdown(("✅" if st.session_state["bom"] is not None else "⚠️") + " BOM")
    r3.markdown(("✅" if st.session_state["index"] is not None else "⚠️") + " Document index")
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
            if llm is None:
                st.warning("No API key / offline mode: a deterministic report will be produced without the model.")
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
        if not run:
            track.markdown(tracker_html(ctx.stage_status), unsafe_allow_html=True)
        st.markdown("---")
        st.markdown(ctx.final_report)
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Report (Markdown)", ctx.final_report, "production_readiness_report.md", width="stretch")
        try:
            d2.download_button("⬇ Report (Excel)", wf.report_to_excel(ctx), "production_readiness_report.xlsx", width="stretch")
        except Exception as exc:
            d2.warning(f"Excel export failed: {exc}")
        st.markdown("### Workflow details")
        with st.expander(f"Stage 1 · Plan ({ctx.plan_source or 'n/a'}) · {ctx.timings.get('planning', 0)}s"):
            st.json(ctx.plan)
        with st.expander(f"Stage 2 · Evidence · {ctx.timings.get('generation', 0)}s"):
            for ev in ctx.evidence.values():
                st.markdown(f"**{ev['title']}** — `{ev['status']}`" + (f" — {ev['error']}" if ev.get("error") else ""))
                if ev.get("facts"):
                    st.json({k: wf.fmt_num(v) for k, v in ev["facts"].items()})
                if ev.get("table") is not None:
                    st.dataframe(ev["table"], width="stretch", hide_index=True)
                for a in ev.get("answers", []):
                    st.markdown(f"*Q:* {a['question']}\n\n*A:* {a['answer']}")
        with st.expander(f"Stage 3 · Review issues & changes · {ctx.timings.get('refinement', 0)}s"):
            for i, issues in enumerate(ctx.review_issues, start=1):
                st.markdown(f"**Review round {i}**: " + ("no issues" if not issues else ""))
                for it in issues:
                    st.markdown(f"- *{it['section']}*: {it['problem']}")
            st.markdown("**Changes made**")
            for c in ctx.changes:
                st.markdown(f"- {c}")
        if ctx.errors:
            with st.expander("Errors & warnings"):
                for e in ctx.errors:
                    st.markdown(f"- {e}")
        with st.expander("Logs"):
            st.code("\n".join(ctx.logs))

# ------------------------------------------------------------------ footer
st.markdown('<div class="pbi-footer">Streamlit-Powered by AI-Groq-LLM</div>', unsafe_allow_html=True)
