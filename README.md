<div align="center">

# 🏭 MatriAI

### AI-Powered Material Inventory & Manufacturing Management System

*From scattered spreadsheets and certificates to a clear, auditable view of what material you can actually use.*

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![FAISS](https://img.shields.io/badge/Search-FAISS-0467DF?style=for-the-badge)
![Tesseract](https://img.shields.io/badge/OCR-Tesseract-2E7D32?style=for-the-badge)

[✨ Features](#-features) · [🚀 Quick Start](#-quick-start) · [☁️ Deploy](#️-deploy-to-streamlit-cloud) · [📖 Usage](#-using-the-app) · [🛠 Troubleshooting](#-troubleshooting)

</div>

---

## 📌 Overview

**MatriAI** is a decision-support app for fabrication and manufacturing teams: **Stores, QC, Production and Planning**.

It brings inventory sheets, BOMs and technical documents (MTCs, specs, inspection records) into one place, so teams can see:

- 📦 **What material is really usable** after reservations and QC blocks
- 🧾 **What is short** against a work order or BOM
- 🔗 **What the paperwork says** about a given grade or heat number
- 📄 **A ready-to-review Production Readiness Report**, on screen and as a PDF

> **Usable Stock = Total − Reserved − Pending QC − QC Hold − Rejected** *(floored at zero per lot)*

All quantities are calculated in **pandas**. The language model never does arithmetic. It only writes narrative from verified figures.

---

## ✨ Features

| | Tab | What it does |
|---|---|---|
| 📊 | **Dashboard** | KPI cards, three gauges (Usable Index, Readiness Ratio, Hold/QC %), charts for stock composition, stock by location, BOM readiness and Top 10 grades, an operational-readiness strip, and the Ask Q&A Assistant |
| 📦 | **Inventory** | Multi-file Excel/CSV upload, automatic and editable column mapping, add a new lot, search and filters, inline editing, colour-coded status, CSV/Excel export |
| 🧾 | **BOM Analysis** | Compares each BOM line with usable stock of its grade (Available / Partial / Shortage) and exports a shortage report |
| 🔗 | **Traceability & Handoffs** | Finds MTC / inspection excerpts for a selected lot, plus a cross-department handoff log with sign-off |
| 📄 | **Documents** | Upload PDF, Excel, CSV and scanned images, OCR for scans, build a hybrid semantic + keyword index |
| 🤖 | **AI Workflow** | Generates the Production Readiness Report with a PDF download |

### 🏷️ Lot status logic

| Status | Meaning |
|---|---|
| 🟢 **Available** | Nothing blocked |
| 🟡 **Partly blocked** | Usable stock is below 99% of total |
| 🔴 **Unusable** | Usable stock is zero |

---

## 🔍 Hybrid Document Search

Document retrieval blends **meaning** and **exact terms**:

| Layer | Technology | Strength |
|---|---|---|
| **Semantic** | `fastembed` (ONNX, all-MiniLM-L6-v2) + **FAISS** | Finds paraphrases, e.g. "failed inspection" ↔ "rejected / non-conforming" |
| **Keyword** | scikit-learn **TF-IDF** | Exact heat numbers, grades and values |

- Final score = **70% semantic + 30% keyword**.
- The Documents tab shows the active **Search mode**.
- If the embedding model or FAISS cannot load, the app **falls back automatically** (FAISS → NumPy → TF-IDF only) instead of failing.
- First run downloads a model of about 90 MB, then caches it.

---

## 💬 Ask Q&A Assistant

Ask questions in plain language from the Dashboard.

- **Scope:** `All Sources` · `Documents Only` · `Inventory & BOM`
- **Quick prompts:** Executive Summary · QC Holds / Rejects · Heat & Grade Check · BOM Shortages
- **Transparent answers:** source documents are listed and retrieved excerpts can be expanded
- **Graceful fallback:** if the model or key is unavailable, the top matching excerpts are shown instead
- **Export:** download the conversation as Markdown

---

## 🔎 OCR for Scanned Documents

| Input | How it is handled |
|---|---|
| **Digital PDF** | Text is read directly (fast path) |
| **Scanned PDF** | Pages with almost no embedded text are rasterized with PyMuPDF and OCR'd with Tesseract, page by page |
| **Images** (PNG, JPG, TIFF) | OCR'd directly, including multi-page TIFF. Images are auto-rotated, converted to grayscale, contrast-adjusted and upscaled first |

- ⚙️ **Page cap:** 60 OCR pages per index build, to protect the free-tier server
- 🌍 **Languages:** set in the sidebar (`eng` by default; combine like `eng+urd` with the matching Tesseract language package)

> ⚠️ **OCR can misread characters** such as `0`/`O` or `1`/`l`. Always verify heat numbers and values against the original certificate.

---

## 🤖 AI Workflow

```mermaid
flowchart LR
    A[📥 Inputs<br/>Inventory · BOM · Docs] --> B[1 · Planning<br/>KPIs & counts]
    B --> C[2 · Generation<br/>Deterministic draft]
    C --> D{LLM available?}
    D -- Yes --> E[Groq rewrites using<br/>verified numbers only]
    D -- No --> F[Offline report]
    E --> G[3 · Refinement]
    F --> G
    G --> H[📄 Report + PDF]
```

1. **Planning:** collects inventory KPIs, BOM line count and indexed document count.
2. **Generation:** builds a deterministic Markdown report from computed figures (Executive Summary, Inventory Position, QC Holds and Rejections, BOM Coverage and Shortages, Traceability and Documents, Recommended Actions). If a Groq model is available, it rewrites this into a fuller report, adding a Risks section, using only the verified numbers.
3. **Refinement:** the stage is tracked in the UI. The *Max refinement loops* slider exists, but automatic review/rewrite loops are not implemented yet.

If the model is unavailable or **Offline mode** is on, the deterministic report is used and a note is added.

### 📑 PDF Report

An A4 report laid out with common document-control practice (ISO 9001-style, *not* a certified compliance document):

- 🗂 Cover page with a document control table (document number, revision, date, department lens, data sources, model used)
- ✍️ Review and approval block: Prepared by / Reviewed by (QA) / Approved by
- 🔖 Header with document number and revision, and *Page X of Y* footer on every page
- 📎 **Appendix A:** calculated inventory indicators
- 📎 **Appendix B:** BOM coverage and shortages
- 📎 **Appendix C:** basis of preparation and limitations

Every report is marked **Draft: requires review and approval**.

---

## 🗂 Project Structure

```text
matriai/
├── app.py             # UI: page setup, CSS, sidebar, tabs, dashboard, Q&A
├── workflow.py        # data layer, FAISS + TF-IDF hybrid index, OCR extraction, Groq client, report workflow
├── report_pdf.py      # PDF report builder (ReportLab)
├── requirements.txt   # Python dependencies
├── packages.txt       # system packages for Streamlit Cloud (Tesseract OCR)
└── README.md
```

## 🧰 Tech Stack

All free and open source, apart from the Groq API free tier.

| Area | Tools |
|---|---|
| **UI** | Streamlit, Plotly |
| **Data** | pandas, NumPy, openpyxl |
| **Retrieval** | fastembed (ONNX embeddings), FAISS, scikit-learn (TF-IDF), pypdf |
| **OCR** | Tesseract, pytesseract, PyMuPDF, Pillow |
| **Reports** | ReportLab |
| **LLM** | Groq API (default `openai/gpt-oss-20b`) |

---

## 🚀 Quick Start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Install Tesseract (for OCR)

| OS | Command |
|---|---|
| **Windows** | Install the UB Mannheim build and add it to PATH |
| **macOS** | `brew install tesseract` |
| **Ubuntu / Debian** | `sudo apt install tesseract-ocr` |

> On Windows, if Tesseract is not on PATH, set `pytesseract.pytesseract.tesseract_cmd` in `workflow.py` to your `tesseract.exe` location.

### 🔑 API key (optional but recommended)

Create `.streamlit/secrets.toml` (never commit this file):

```toml
GROQ_API_KEY = "gsk_your_key_here"
```

Get a free key at <https://console.groq.com>. The app also reads a `GROQ_API_KEY` environment variable.

---

## ☁️ Deploy to Streamlit Cloud

<details>
<summary><b>Step-by-step (GitHub web UI → Streamlit Community Cloud)</b></summary>

<br>

1. On github.com click **+ → New repository**, name it `matriai`, make it **Public**, tick *Add a README*, create it.
2. Click **Add file → Upload files** and drag in `app.py`, `workflow.py`, `report_pdf.py`, `requirements.txt`, `packages.txt` and this README. Then **Commit changes**.
3. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app → Deploy a public app from GitHub**.
4. Choose your repo, branch `main`, main file path `app.py`.
5. Open **Advanced settings**, choose Python 3.11, and paste in **Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
6. Click **Deploy**. `packages.txt` installs Tesseract automatically.
7. When the app loads, click **Test connection** in the sidebar.

**`packages.txt`** (add more languages as needed, e.g. `tesseract-ocr-urd`):

```text
tesseract-ocr
tesseract-ocr-eng
```

**Updating later:** upload the changed files via **Add file → Upload files**. Streamlit redeploys automatically (or use **⋮ → Reboot app**).

</details>

---

## 📖 Using the App

| Step | Tab | Action |
|:---:|---|---|
| **1** | 📦 Inventory | Upload Excel/CSV files. Required: grade and total quantity. Optional: thickness, dimensions, heat/batch, reserved, pending QC, QC hold, rejected, location. Fix the column mapping if needed, or raise *Excel header row* if sheets have title rows. You can also **add single lots** or enable **inline editing** and click *Save inventory edits*. |
| **2** | 🧾 BOM | Upload a BOM with grade and required quantity (WO / Ref optional; sequential references are generated if missing). |
| **3** | 📄 Documents | Upload MTCs, specs and inspection records, then click **Build index**. |
| **4** | 🔗 Traceability | Select a lot, click **Trace MTC / Inspection Docs**, and post handoff notes between departments. |
| **5** | 📊 Dashboard | Review KPIs and charts, and ask questions in the Q&A Assistant. |
| **6** | 🤖 AI Workflow | Edit the goal if you like, click **Run workflow**, then download the PDF. |

---

## 🎛 Sidebar Controls

| Control | Purpose |
|---|---|
| **Department Lens** | Stores, QC, Production or Planning. Shown in the traceability tab, dashboard strip and PDF |
| **Model** | Groq model dropdown, or *Custom...* to type any model ID |
| **API key** | Built-in key (Secrets or environment variable) is tried first, then the key typed here |
| **Offline mode** | Skips the model and uses the deterministic report |
| **Persist workspace locally** | Saves inventory, BOM, chat and handoffs to `.matriai_state/workspace_state.json` *(single-user local use only)* |
| **RAG settings** | Chunk size, overlap, top-k, temperature |
| **Excel header row** | Row used as column headings |
| **OCR** | Toggle OCR and set the OCR language code |
| **Clear index / Rebuild / Test connection** | Index and connectivity utilities |

---

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| **"Model not found"** | Groq changes its model list. Choose *Custom...* and enter a current model ID. |
| **"Invalid key" / all keys failed** | Enter your own key in the sidebar or fix the secret under *App settings → Secrets*. The workflow still produces a deterministic report. |
| **"Semantic model unavailable"** | The embedding model could not be downloaded or loaded. Check internet access and that `fastembed` is installed, then reboot the app. The app keeps working with keyword search. |
| **OCR checkbox is disabled** | Tesseract is not installed. Add `packages.txt` on Streamlit Cloud, or install Tesseract locally, then restart. |
| **Scanned PDF gives no text** | Enable **OCR** in the sidebar, then click **Build index** or **Rebuild**. A warning appears if scanned pages were found with OCR off. |
| **OCR text looks wrong** | Use cleaner, higher-resolution scans (300 DPI) and set the correct OCR language. |
| **Columns not detected** | Use the column-mapping expander, or increase the header row number. |
| **Index disappears** | The index lives in memory per session. Rebuild after the app restarts. |
| **PDF report not generated** | A warning shows the reason. Check that `reportlab` is installed. |

---

## ⚠️ Limitations

- 🔍 **Hybrid retrieval** (semantic + keyword) can still miss or mis-rank passages, and OCR errors reduce match quality. If the embedding model cannot load, the app falls back to keyword (TF-IDF) search.
- 🧾 **BOM matching** compares each line with the total usable stock of its grade using a case-insensitive exact match (`SA516 Gr.70` will not match `SA516-70`). Stock is not allocated across lines, so several lines of one grade can each look covered although combined demand exceeds stock.
- 📏 Quantity units are used as provided. No unit conversion is applied.
- 🔁 The workflow's refinement stage does not yet run review loops.
- 💾 Local persistence is single-user only. On Streamlit Cloud, data is not shared or permanent.
- ✅ Reports are drafts. Always verify critical quantities against source records (stock ledger, QC records, certificates).

---

## 🔒 Security

Never commit your API key. Keep it in **Streamlit Secrets** or a local, git-ignored `secrets.toml`.

---

<div align="center">

**Built with ❤️ using Streamlit · Groq · FAISS · Plotly · Tesseract**

*Decision support for manufacturing teams. Verify before you release.*

</div>
