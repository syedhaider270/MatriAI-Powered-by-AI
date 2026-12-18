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
st.set_page_config(page_title="MatriAI", page_icon="🏭", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
:root { --c1:#6C5CE7; --c2:#00B8D9; --c3:#FF7675; --c4:#00B894; --ink:#1e1b4b; }
.stApp { background: linear-gradient(135deg,#f5f7ff 0%,#eefbff 100%); }
.hero { background: linear-gradient(120deg,#6C5CE7,#00B8D9,#FF7675,#6C5CE7); background-size:300% 300%;
  animation: flow 10s ease infinite; border-radius:18px; padding:26px 30px; color:#fff; margin-bottom:18px;
  box-shadow:0 10px 30px rgba(108,92,231,.25); }
.hero h1 { margin:0; font-size:clamp(1.3rem,3.2vw,2.2rem); color:#fff; }
.hero p { margin:6px 0 0; opacity:.92; font-size:clamp(.85rem,1.6vw,1.05rem); }
@keyframes flow { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes rise { from{opacity:0; transform:translateY(12px)} to{opacity:1; transform:none} }
.kpi { background:#fff; border-radius:14px; padding:14px 16px; border-left:5px solid var(--c1);
  box-shadow:0 4px 14px rgba(30,27,75,.08); animation:rise .5s ease both; transition:transform .2s, box-shadow .2s; }
.kpi:hover { transform:translateY(-4px); box-shadow:0 10px 24px rgba(30,27,75,.16); }
.kpi .v { font-size:1.6rem; font-weight:700; color:var(--ink); line-height:1.1; }
.kpi .l { font-size:.78rem; color:#6b7280; text-transform:uppercase; letter-spacing:.04em; }
.kpi.c2{border-color:var(--c2)} .kpi.c3{border-color:var(--c3)} .kpi.c4{border-color:var(--c4)}
.stage { background:#fff; border-radius:14px; padding:12px 14px; text-align:center; font-weight:600;
  box-shadow:0 3px 10px rgba(0,0,0,.06); border-top:4px solid #d1d5db; transition:all .3s; }
.stage.running { border-top-color:var(--c2); animation:pulse 1.2s infinite; }
.stage.done { border-top-color:var(--c4); } .stage.failed { border-top-color:var(--c3); }
.stage.skipped { border-top-color:#9ca3af; opacity:.7; }
@keyframes pulse { 0%,100%{box-shadow:0 0 0 0 rgba(0,184,217,.45)} 50%{box-shadow:0 0 0 10px rgba(0,184,217,0)} }
.badge { padding:2px 10px; border-radius:20px; font-size:.78rem; font-weight:600; color:#fff; }
.stTabs [data-baseweb="tab"] { font-weight:600; }
@media (max-width:768px){ .kpi .v{font-size:1.25rem} .hero{padding:18px} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🏭 MatriAI</h1><p>AI-Powered Intelligent Material Inventory &amp; '
            'Manufacturing Management System</p></div>', unsafe_allow_html=True)

GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile",
               "llama-3.1-8b-instant", "Custom..."]

# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def load_embedder(name: str):
    return wf.get_embedder(name)


def get_default_key() -> str:
    try:
        return str(st.secrets.get("GROQ_API_KEY", "") or "")
    except Exception:  # no secrets file configured
        return ""


def kpi(col, label, value, cls=""):
    col.markdown(f'<div class="kpi {cls}"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def to_files(uploads):
    return [(u.name, u.getvalue()) for u in (uploads or [])]


def excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def status_style(v):
    colors = {"Available": "#00B894", "Partly blocked": "#FDCB6E", "Unusable": "#FF7675",
              "Partial": "#FDCB6E", "Shortage": "#FF7675"}
    c = colors.get(v)
    return f"background-color:{c}; color:#1e1b4b; font-weight:600" if c else ""


def build_llm(temperature: float):
    """Create the LLM client from sidebar settings. Returns None in offline mode."""
    if st.session_state.get("offline"):
        return None
    keys = [("default key", get_default_key()), ("your key", st.session_state.get("user_key", ""))]
    llm = wf.LLMClient(st.session_state["model"], keys, temperature=temperature)
    return llm if llm.configured else None


for k, v in {"inventory": None, "inv_warn": [], "bom": None, "bom_warn": [], "index": None,
             "chat": [], "result": None, "doc_warn": []}.items():
    st.session_state.setdefault(k, v)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    choice = st.selectbox("Model", GROQ_MODELS, index=0)
    model = st.text_input("Custom model ID", value="openai/gpt-oss-20b") if choice == "Custom..." else choice
    st.session_state["model"] = model.strip() or "openai/gpt-oss-20b"
    default_key = get_default_key()
    st.session_state["user_key"] = st.text_input(
        "Your Groq API key (optional)", type="password",
        help="Used if the built-in key is missing or rejected.")
    st.caption("🔑 Built-in key: " + ("configured" if default_key else "not set") +
               " · Your key: " + ("entered" if st.session_state["user_key"] else "empty"))
    st.session_state["offline"] = st.checkbox("Offline mode (no LLM, deterministic report)", value=False)
    st.subheader("RAG")
    chunk_size = st.slider("Chunk size (characters)", 300, 3000, 1000, 100)
    overlap = st.slider("Chunk overlap", 0, 500, 150, 25)
    top_k = st.slider("Top-k chunks", 1, 12, 5)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    header_row = st.number_input("Excel header row (0 = first row)", 0, 30, 0)
    ocr_ok, ocr_msg = wf.ocr_available()
    use_ocr = st.checkbox("OCR for scanned PDFs / images", value=ocr_ok, disabled=not ocr_ok,
                          help="Reads pages that have no text layer. Slower; check critical values.")
    ocr_lang = st.text_input("OCR language code", value="eng", disabled=not ocr_ok,
                             help="Tesseract code, e.g. eng, or eng+urd if that language pack is installed.")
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
    ["📊 Dashboard", "📦 Inventory", "🧾 BOM Analysis", "💬 Document Assistant", "🤖 AI Workflow"])

# ---------------------------------------------------------------- Inventory
with tab_inv:
    st.subheader("Inventory upload")
    ups = st.file_uploader("Inventory files (Excel / CSV)", type=["xlsx", "xlsm", "xls", "csv"],
                           accept_multiple_files=True, key="inv_up")
    if ups:
        try:
            raw = wf.combine_tables(to_files(ups), int(header_row))
            auto = wf.auto_map_columns([c for c in raw.columns if c != "source_file"],
                                       wf.INV_SYNONYMS, wf.INV_FUZZY_ORDER)
            with st.expander("Column mapping (fix if a column was matched wrongly)", expanded=len(auto) < 6):
                opts = ["(none)"] + [c for c in raw.columns if c != "source_file"]
                mapping, cols = {}, st.columns(3)
                for i, (fld, label) in enumerate(wf.INV_LABELS.items()):
                    pre = auto.get(fld)
                    sel = cols[i % 3].selectbox(label, opts, index=opts.index(pre) if pre in opts else 0,
                                                key=f"inv_map_{fld}")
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
        st.info("Upload an inventory file to begin. Needed: material grade and total quantity; "
                "thickness, dimensions, heat no, reserved / QC / rejected quantities and location are optional.")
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
        st.dataframe(show.style.map(status_style, subset=["Status"]), width="stretch", hide_index=True)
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
            auto = wf.auto_map_columns([c for c in raw.columns if c != "source_file"],
                                       wf.BOM_SYNONYMS, wf.BOM_FUZZY_ORDER)
            with st.expander("BOM column mapping", expanded=len(auto) < 3):
                opts = ["(none)"] + [c for c in raw.columns if c != "source_file"]
                mp, cols = {}, st.columns(3)
                for i, (fld, label) in enumerate(wf.BOM_LABELS.items()):
                    pre = auto.get(fld)
                    sel = cols[i % 3].selectbox(label, opts, index=opts.index(pre) if pre in opts else 0,
                                                key=f"bom_map_{fld}")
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
        st.dataframe(res.style.map(status_style, subset=["Status"]), width="stretch", hide_index=True)
        short = res[res["Status"] != "Available"]
        st.download_button("⬇ Shortage report (Excel)", excel_bytes(short), "shortage_report.xlsx")

# ---------------------------------------------------------------- RAG
with tab_rag:
    st.subheader("Document assistant")
    dups = st.file_uploader("MTCs, specs, inspection records (PDF / Excel / CSV / scanned images)",
                            type=["pdf", "xlsx", "xlsm", "xls", "csv", "png", "jpg", "jpeg", "tif", "tiff"],
                            accept_multiple_files=True, key="doc_up")
    if dups and (st.button("Build index", type="primary") or rebuild):
        with st.status("Extracting text (scanned pages are read with OCR and take longer)...", expanded=True) as xs:
            chunks, warns = wf.extract_chunks(to_files(dups), chunk_size, overlap, int(header_row),
                                              ocr=use_ocr, ocr_lang=(ocr_lang.strip() or "eng"),
                                              progress=lambda m: xs.write(m))
            xs.update(label=f"Extracted {len(chunks)} chunks", state="complete", expanded=False)
        st.session_state["doc_warn"] = warns
        try:
            bar = st.progress(0.0, text="Embedding chunks...")
            embedder = load_embedder(wf.DEFAULT_EMBED_MODEL)
            st.session_state["index"] = wf.build_index(
                chunks, wf.default_embed_fn(embedder=embedder), lambda f: bar.progress(f, text="Embedding chunks..."))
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
    index = st.session_state["index"]
    if index is None:
        st.info("Upload documents and click **Build index** to start asking questions.")
    else:
        for m in st.session_state["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        q = st.chat_input("Ask about your documents...")
        if q:
            st.session_state["chat"].append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Searching and answering..."):
                    hits = index.search(q, top_k)
                    llm = build_llm(temperature)
                    try:
                        if llm is None:
                            raise wf.LLMUnavailable("No API key available, or offline mode is on.")
                        ans = wf.answer_from_context(llm, q, hits)
                    except wf.LLMError as exc:
                        ans = f"⚠️ The model could not answer ({exc}). Raw matches are listed below."
                    srcs = list(dict.fromkeys(h["label"] for h in hits))
                    text = ans + "\n\n**Sources:** " + "; ".join(f"`{s}`" for s in srcs)
                st.markdown(text)
            st.session_state["chat"].append({"role": "assistant", "content": text})

# ---------------------------------------------------------------- Dashboard
with tab_dash:
    inv, bom = st.session_state["inventory"], st.session_state["bom"]
    if inv is None:
        st.info("Upload inventory in the **Inventory** tab to see the dashboard.")
    else:
        k = wf.inventory_kpis(inv)
        n_short = 0
        if bom is not None:
            n_short = int((wf.analyze_bom(inv, bom)["Status"] != "Available").sum())
        idx = st.session_state["index"]
        cols = st.columns(6)
        kpi(cols[0], "Material lines", int(k["total_lines"]))
        kpi(cols[1], "Usable stock", wf.fmt_num(k["usable_stock"]), "c4")
        kpi(cols[2], "QC hold", wf.fmt_num(k["qc_hold"]), "c2")
        kpi(cols[3], "Rejected", wf.fmt_num(k["rejected"]), "c3")
        kpi(cols[4], "Short BOM lines", n_short, "c3")
        kpi(cols[5], "Indexed chunks", len(idx.chunks) if idx else 0)
        st.write("")
        ch1, ch2 = st.columns(2)
        by_grade = inv.groupby("grade", as_index=False)[["usable_stock", "total_qty"]].sum()
        ch1.plotly_chart(px.bar(by_grade, x="grade", y="usable_stock", title="Usable stock by grade",
                                color="usable_stock", color_continuous_scale="Viridis"), width="stretch")
        split = pd.DataFrame({"Status": ["Usable", "Reserved", "Pending QC", "QC hold", "Rejected"],
                              "Qty": [k["usable_stock"], k["reserved"], k["pending_qc"], k["qc_hold"], k["rejected"]]})
        ch2.plotly_chart(px.pie(split, names="Status", values="Qty", hole=.5, title="Stock by QC status",
                                color_discrete_sequence=["#00B894", "#74b9ff", "#FDCB6E", "#6C5CE7", "#FF7675"]),
                         width="stretch")
        loc = inv.assign(location=inv["location"].replace("", "(unspecified)")).groupby(
            "location", as_index=False)["usable_stock"].sum()
        st.plotly_chart(px.bar(loc, x="location", y="usable_stock", title="Usable stock by location",
                               color_discrete_sequence=["#00B8D9"]), width="stretch")

# ---------------------------------------------------------------- AI Workflow
ICONS = {"pending": "⚪", "running": "🔵", "done": "✅", "failed": "❌", "skipped": "⏭"}
STAGES = [("planning", "1 · Planning"), ("generation", "2 · Generation"), ("refinement", "3 · Refinement")]


def tracker_html(status: dict) -> str:
    cells = "".join(f'<div style="flex:1"><div class="stage {status[s]}">{ICONS[status[s]]} {lbl}</div></div>'
                    for s, lbl in STAGES)
    return f'<div style="display:flex;gap:10px;flex-wrap:wrap">{cells}</div>'


with tab_wf:
    st.subheader("Production Readiness Report workflow")
    st.caption("Planning → Content generation → Refinement. Quantities come from pandas; the model only plans, "
               "retrieves, writes and reviews.")
    r1, r2, r3 = st.columns(3)
    r1.markdown(("✅" if st.session_state["inventory"] is not None else "⚠️") + " Inventory")
    r2.markdown(("✅" if st.session_state["bom"] is not None else "⚠️") + " BOM")
    r3.markdown(("✅" if st.session_state["index"] is not None else "⚠️") + " Document index")
    goal = st.text_area("Goal", value=wf.DEFAULT_GOAL, height=90)
    mx = st.slider("Max refinement loops", 0, 2, 2)
    run = st.button("▶ Run workflow", type="primary")
    track, bar, msg = st.empty(), st.empty(), st.empty()
    live = {s: "pending" for s, _ in STAGES}

    if run:
        inputs = wf.WorkflowInputs(st.session_state["inventory"], st.session_state["bom"], st.session_state["index"],
                                   st.session_state["inv_warn"] + st.session_state["bom_warn"])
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
        d1.download_button("⬇ Report (Markdown)", ctx.final_report, "production_readiness_report.md",
                           width="stretch")
        try:
            d2.download_button("⬇ Report (Excel)", wf.report_to_excel(ctx), "production_readiness_report.xlsx",
                               width="stretch")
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
