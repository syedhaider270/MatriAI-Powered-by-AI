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
    page_title="MatriAI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --primary: #1e3a8a;
  --primary-light: #3b82f6;
  --accent: #0f766e;
  --warn: #d97706;
  --danger: #dc2626;
  --bg: #f4f6f9;
  --surface: #ffffff;
  --border: #e2e8f0;
  --ink: #0f172a;
  --muted: #64748b;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
}

.stApp {
  background-color: var(--bg);
}

/* Compact outer padding so everything fits cleanly at 100% zoom */
.block-container {
  padding-top: 1rem !important;
  padding-bottom: 1.25rem !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
  max-width: 100% !important;
}

/* Slim, executive header */
.hero {
  background: linear-gradient(110deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
  border-radius: 12px;
  padding: 14px 20px;
  color: #ffffff;
  margin-bottom: 12px;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
.hero h1 {
  margin: 0;
  font-size: 1.35rem;
  font-weight: 700;
  color: #ffffff;
  letter-spacing: -0.02em;
}
.hero p {
  margin: 2px 0 0;
  opacity: 0.88;
  font-size: 0.82rem;
  color: #e2e8f0;
}
.hero-badge {
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.22);
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 0.75rem;
  font-weight: 600;
  color: #f8fafc;
}

/* Compact KPI cards */
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 3px solid var(--primary);
  border-radius: 10px;
  padding: 10px 12px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  transition: box-shadow 0.18s ease, transform 0.18s ease;
}
.kpi:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 10px rgba(15, 23, 42, 0.08);
}
.kpi .v {
  font-size: 1.28rem;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.15;
}
.kpi .l {
  font-size: 0.70rem;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-top: 2px;
}
.kpi.c2 { border-top-color: var(--warn); }
.kpi.c3 { border-top-color: var(--danger); }
.kpi.c4 { border-top-color: var(--accent); }

/* Ask panel card on Dashboard */
.ask-header {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 4px solid var(--primary-light);
  border-radius: 10px;
  padding: 10px 14px;
  margin-bottom: 8px;
}
.ask-header h3 {
  margin: 0;
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--ink);
}
.ask-header p {
  margin: 2px 0 0;
  font-size: 0.76rem;
  color: var(--muted);
}

/* Stage tracker */
.stage {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 3px solid #cbd5e1;
  border-radius: 10px;
  padding: 9px 12px;
  text-align: center;
  font-size: 0.85rem;
  font-weight: 600;
}
.stage.running { border-top-color: var(--primary-light); }
.stage.done { border-top-color: var(--accent); }
.stage.failed { border-top-color: var(--danger); }
.stage.skipped { border-top-color: #94a3b8; opacity: 0.75; }

/* Tighten tabs and headings */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 10px;
}
.stTabs [data-baseweb="tab"] {
  font-weight: 600;
  font-size: 0.86rem;
  padding: 6px 14px;
  border-radius: 8px 8px 0 0;
}
div[data-testid="stVerticalBlock"] > div {
  gap: 0.55rem;
}
div[data-testid="stChatMessage"] {
  padding: 0.5rem 0.7rem;
  border-radius: 8px;
  font-size: 0.85rem;
}
.chart-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 4px 6px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="hero">
      <div>
        <h1>🏭 MatriAI</h1>
        <p>Intelligent Material Inventory, BOM Readiness &amp; Document Q&amp;A</p>
      </div>
      <div class="hero-badge">100% Zoom Fit · Unified Analytics &amp; RAG</div>
    </div>
    """,
    unsafe_allow_html=True,
)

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


def kpi(col, label, value, cls=""):
    col.markdown(
        f'<div class="kpi {cls}"><div class="v">{value}</div><div class="l">{label}</div></div>',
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
        "Available": "#dcfce7",
        "Partly blocked": "#fef3c7",
        "Unusable": "#fee2e2",
        "Partial": "#fef3c7",
        "Shortage": "#fee2e2",
    }
    text_colors = {
        "Available": "#166534",
        "Partly blocked": "#92400e",
        "Unusable": "#991b1b",
        "Partial": "#92400e",
        "Shortage": "#991b1b",
    }
    c = colors.get(v)
    tc = text_colors.get(v, "#0f172a")
    return f"background-color:{c}; color:{tc}; font-weight:600" if c else ""


def compact_chart(fig, height=235):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=32, b=8),
        paper_bgcolor="rgba(255,255,255,1)",
        plot_bgcolor="rgba(248,250,252,1)",
        font=dict(family="Inter, sans-serif", size=11, color="#0f172a"),
        title=dict(font=dict(size=12.5, color="#0f172a"), x=0.02, y=0.95),
        legend=dict(font=dict(size=10), orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    fig.update_xaxes(tickfont=dict(size=10), title_font=dict(size=10.5))
    fig.update_yaxes(tickfont=dict(size=10), title_font=dict(size=10.5))
    return fig


def build_llm(temperature: float):
    if st.session_state.get("offline"):
        return None
    keys = [("default key", get_default_key()), ("your key", st.session_state.get("user_key", ""))]
    llm = wf.LLMClient(st.session_state["model"], keys, temperature=temperature)
    return llm if llm.configured else None


def run_chat_question(q: str, top_k: int, temperature: float):
    """Answer any question across indexed documents (with live inventory/BOM fallback context)."""
    st.session_state["chat"].append({"role": "user", "content": q})
    index = st.session_state.get("index")
    inv = st.session_state.get("inventory")
    bom = st.session_state.get("bom")
    llm = build_llm(temperature)

    if index is not None:
        hits = index.search(q, top_k)
        srcs = list(dict.fromkeys(h["label"] for h in hits))
    else:
        hits, srcs = [], []

    try:
        if llm is None:
            raise wf.LLMUnavailable("No API key available, or offline mode is on.")
        ans = wf.answer_any_question(llm, q, hits, inventory=inv, bom=bom)
    except wf.LLMError as exc:
        if hits:
            ans = f"⚠️ Model unavailable ({exc}). Top matching excerpts:\n\n" + "\n\n".join(
                f"- **[{h['label']}]** {h['text'][:240].strip()}..." for h in hits[:3]
            )
        else:
            ans = f"⚠️ Model unavailable ({exc}). Upload & index documents or enable your API key."

    if srcs:
        text = ans + "\n\n**Sources:** " + "; ".join(f"`{s}`" for s in srcs)
    else:
        text = ans
    st.session_state["chat"].append({"role": "assistant", "content": text})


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

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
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
        "🔑 Built-in key: "
        + ("configured" if default_key else "not set")
        + " · Your key: "
        + ("entered" if st.session_state["user_key"] else "empty")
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
    ["📊 Dashboard & Ask", "📦 Inventory", "🧾 BOM Analysis", "📄 Documents", "🤖 AI Workflow"]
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
        kpi(b, "Available", int(cnt.get("Available", 0)), "c4")
        kpi(c, "Partial", int(cnt.get("Partial", 0)), "c2")
        kpi(d, "Shortage", int(cnt.get("Shortage", 0)), "c3")
        st.dataframe(res.style.map(status_style, subset=["Status"]), width="stretch", hide_index=True, height=340)
        short = res[res["Status"] != "Available"]
        st.download_button("⬇ Shortage report (Excel)", excel_bytes(short), "shortage_report.xlsx")

# ---------------------------------------------------------------- Documents / RAG Indexing
with tab_rag:
    st.subheader("Upload & index documents")
    st.caption("Upload MTCs, specs, inspection records, BOMs or scanned images. Once indexed, ask any question right from the **Dashboard & Ask** tab.")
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
            st.success(f"Indexed {len(chunks)} chunks from {st.session_state['index'].n_files} file(s). You can now ask questions in the **Dashboard & Ask** tab.")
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

# ---------------------------------------------------------------- Dashboard & Ask
with tab_dash:
    inv, bom, idx = st.session_state["inventory"], st.session_state["bom"], st.session_state["index"]

    # KPI Row (compact, always visible at top)
    if inv is not None:
        k = wf.inventory_kpis(inv)
        n_short = int((wf.analyze_bom(inv, bom)["Status"] != "Available").sum()) if bom is not None else 0
        kcols = st.columns(6)
        kpi(kcols[0], "Material lines", int(k["total_lines"]))
        kpi(kcols[1], "Usable stock", wf.fmt_num(k["usable_stock"]), "c4")
        kpi(kcols[2], "QC hold", wf.fmt_num(k["qc_hold"]), "c2")
        kpi(kcols[3], "Rejected", wf.fmt_num(k["rejected"]), "c3")
        kpi(kcols[4], "Short BOM lines", n_short, "c3")
        kpi(kcols[5], "Indexed chunks", len(idx.chunks) if idx else 0)
    else:
        kcols = st.columns(3)
        kpi(kcols[0], "Inventory", "Not loaded", "c2")
        kpi(kcols[1], "BOM", "Loaded" if bom is not None else "Not loaded", "c4" if bom is not None else "c2")
        kpi(kcols[2], "Indexed chunks", len(idx.chunks) if idx else 0, "c4" if idx else "")

    # Main split: Left = Compact Charts (fits 100% zoom), Right = Professional Ask Interface
    col_charts, col_ask = st.columns([1.45, 1.0], gap="medium")

    with col_charts:
        if inv is None:
            st.info("Upload an inventory file in the **Inventory** tab to populate charts. You can still ask questions about indexed documents on the right.")
        else:
            c_top1, c_top2 = st.columns(2, gap="small")
            by_grade = inv.groupby("grade", as_index=False)["usable_stock"].sum().sort_values("usable_stock", ascending=False).head(10)
            fig_grade = px.bar(
                by_grade,
                x="grade",
                y="usable_stock",
                title="Top Grades — Usable Stock",
                color_discrete_sequence=["#1e3a8a"],
            )
            c_top1.plotly_chart(compact_chart(fig_grade, height=225), width="stretch", config={"displayModeBar": False})

            split = pd.DataFrame({
                "Status": ["Usable", "Reserved", "Pending QC", "QC hold", "Rejected"],
                "Qty": [k["usable_stock"], k["reserved"], k["pending_qc"], k["qc_hold"], k["rejected"]],
            })
            fig_pie = px.pie(
                split,
                names="Status",
                values="Qty",
                hole=0.52,
                title="Stock by QC Status",
                color_discrete_sequence=["#0f766e", "#3b82f6", "#f59e0b", "#6366f1", "#dc2626"],
            )
            c_top2.plotly_chart(compact_chart(fig_pie, height=225), width="stretch", config={"displayModeBar": False})

            loc = (
                inv.assign(location=inv["location"].replace("", "(unspecified)"))
                .groupby("location", as_index=False)["usable_stock"]
                .sum()
                .sort_values("usable_stock", ascending=False)
                .head(12)
            )
            fig_loc = px.bar(
                loc,
                x="location",
                y="usable_stock",
                title="Usable Stock by Location",
                color_discrete_sequence=["#0f766e"],
            )
            st.plotly_chart(compact_chart(fig_loc, height=215), width="stretch", config={"displayModeBar": False})

    with col_ask:
        st.markdown(
            """
            <div class="ask-header">
              <h3>💬 Ask MatriAI</h3>
              <p>Ask any question across uploaded MTCs, specs, inspection records, inventory &amp; BOM.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick suggestion chips
        q_cols = st.columns(2)
        quick_prompts = [
            "Summarize key findings",
            "Any QC holds or rejections?",
            "List heat numbers & grades",
            "Shortage summary",
        ]
        for i, qp in enumerate(quick_prompts):
            if q_cols[i % 2].button(qp, key=f"qp_{i}", width="stretch"):
                with st.spinner("Searching & answering..."):
                    run_chat_question(qp, top_k, temperature)
                st.rerun()

        # Scrollable chat history container sized for 100% zoom
        chat_box = st.container(height=285, border=True)
        with chat_box:
            if not st.session_state["chat"]:
                st.caption("No questions yet. Type any question below or click a quick prompt above.")
            for m in st.session_state["chat"]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

        # Professional Ask form
        with st.form("dashboard_ask_form", clear_on_submit=True):
            user_q = st.text_input(
                "Ask a question",
                placeholder="e.g., What is the yield strength for Heat HT-640219?",
                label_visibility="collapsed",
            )
            fc1, fc2 = st.columns([3, 1])
            ask_submitted = fc1.form_submit_button("Ask", type="primary", width="stretch")
            clear_chat = fc2.form_submit_button("Clear", width="stretch")

        if clear_chat:
            st.session_state["chat"] = []
            st.rerun()
        if ask_submitted and user_q.strip():
            with st.spinner("Searching & answering..."):
                run_chat_question(user_q.strip(), top_k, temperature)
            st.rerun()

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
