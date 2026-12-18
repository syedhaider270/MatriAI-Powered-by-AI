# 🏭 MatriAI

**AI-Powered Intelligent Material Inventory & Manufacturing Management System**

MatriAI is a decision-support app for fabrication and manufacturing teams (Stores, QC, Production, Planning). It turns scattered inventory sheets, BOMs and technical documents into a clear picture of what material is really usable, what is short, and what the paperwork says, and it can generate a **Production Readiness Report** automatically through a 3-stage AI workflow.

## Features

| Tab | What it does |
|---|---|
| 📊 Dashboard | KPI cards and Plotly charts: usable stock by grade, QC status split, stock by location |
| 📦 Inventory | Upload Excel/CSV, automatic column mapping (editable), search and filter, colour-coded status, download results |
| 🧾 BOM Analysis | Matches each BOM line to usable stock: Available / Partial / Shortage, heat numbers and locations to issue from, stock stuck in QC, shortage report download |
| 💬 Document Assistant | Upload MTCs, specs and inspection records (PDF/Excel/CSV), RAG with FAISS, answers cite file and page/sheet |
| 🤖 AI Workflow | Planning → Content generation → Refinement, producing a downloadable Production Readiness Report |

**Usable Stock = Total − Reserved − Pending QC − QC Hold − Rejected**

All quantities are calculated in pandas. The language model never does arithmetic: it only plans, retrieves, writes and reviews.

## The AI workflow

1. **Planning**: the model returns a JSON task plan (validated against a schema; one correction retry, then a rule-based default plan).
2. **Content generation**: data tasks run in pandas, document tasks run FAISS retrieval plus a grounded answer, then each report section is drafted from the collected evidence only.
3. **Refinement**: automatic checks (numbers not in the evidence, unknown citations, contradictions with computed shortages) plus a model reviewer. Flagged sections are rewritten (max 2 loops). The report ends with a "changes made" log and a "Data gaps & warnings" section.

All stages share one `WorkflowContext` object. A failed task never crashes the run: it is marked failed and flagged in the report. If the model is unavailable, a deterministic report is built from the pandas results.

## Project structure

```
app.py            # UI only: page setup, CSS, sidebar, tabs
workflow.py       # data layer, RAG layer, Groq client, 3-stage workflow (no Streamlit import)
requirements.txt  # dependencies
README.md
```

## Tech stack (free / open source)

Streamlit · pandas · FAISS (CPU) · sentence-transformers (`all-MiniLM-L6-v2`) · Groq API with open-source models (default `openai/gpt-oss-20b`) · Plotly · pypdf

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional: create `.streamlit/secrets.toml` with your key (never commit this file):

```toml
GROQ_API_KEY = "gsk_your_key_here"
```

Get a free key at <https://console.groq.com>.

## Deploy (GitHub web UI → Streamlit Community Cloud)

1. On github.com click **+ → New repository**, name it `matriai`, make it **Public**, tick *Add a README*, create it.
2. Click **Add file → Upload files**, drag in `app.py`, `workflow.py`, `requirements.txt` (and this README), then **Commit changes**.
3. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app → Deploy a public app from GitHub**.
4. Choose your repo, branch `main`, main file path `app.py`.
5. Open **Advanced settings**, choose Python 3.11, and paste in **Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
6. Click **Deploy**. The first build installs PyTorch and takes several minutes.
7. When the app loads, click **Test connection** in the sidebar.

To update later: upload the changed files to the repo through **Add file → Upload files**; Streamlit redeploys automatically (or use **⋮ → Reboot app**).

## Using the app

1. **Inventory tab**: upload one or more Excel/CSV files. Needed: material grade and total quantity. Optional: thickness, dimensions, heat/batch no, reserved, pending QC, QC hold, rejected, location. Fix the column mapping if a column was matched wrongly. If sheets have title rows above the headings, raise **Excel header row** in the sidebar.
2. **BOM tab**: upload a BOM with at least material grade and required quantity.
3. **Document Assistant**: upload documents, click **Build index**, then ask questions.
4. **AI Workflow**: edit the goal if you like and click **Run workflow**.

Grade matching ignores spaces, hyphens and the word "Gr/Grade", so `SA 516 Gr 70` matches `SA516-70`.

## Sidebar controls

- **Model**: dropdown of Groq models, or choose *Custom...* and type any model ID.
- **API key**: the built-in key comes from Streamlit Secrets; if it is missing or rejected, the key typed here is used.
- **Offline mode**: skips the model and produces the deterministic report.
- Chunk size, overlap, top-k, temperature, **Clear index**, **Rebuild**, **Test connection**.

## Troubleshooting

| Problem | Fix |
|---|---|
| App restarts or runs out of memory | The free tier has about 1 GB RAM. Swap sentence-transformers for the lighter `fastembed`. |
| "Model not found" | Groq changes its model list. Choose *Custom...* and enter a current model ID. |
| "Invalid key" / all keys failed | Enter your own key in the sidebar or fix the secret under **App settings → Secrets**. The workflow still produces a deterministic report. |
| Scanned PDF gives no text | OCR is not supported. Use PDFs with a text layer. |
| Columns not detected | Use the column-mapping expander, or increase the header row number. |
| Rate-limit messages | The app retries with exponential backoff; reduce top-k or use a smaller model. |

## Limitations

- No OCR for scanned PDFs.
- The first run downloads the embedding model.
- BOM lines are allocated in order, so earlier lines take stock first.
- Review of the report is automated; always verify critical quantities against source records.

## Security

Never commit your API key. Keep it in Streamlit Secrets (or a local, git-ignored `secrets.toml`).
