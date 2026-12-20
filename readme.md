<div align="center">

# 🏭 MatriAI

### AI-Powered Material Inventory & Manufacturing Management System

*From scattered spreadsheets and certificates to a clear, auditable view of what material you can actually use.*

<p>
  <img src="https://img.shields.io/badge/PYTHON-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/STREAMLIT-APP-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit App" />
  <img src="https://img.shields.io/badge/GROQ-LLM-F55036?style=for-the-badge&logo=groq&logoColor=white" alt="Groq LLM" />
  <img src="https://img.shields.io/badge/PLOTLY-CHARTS-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly Charts" />
  <img src="https://img.shields.io/badge/SEARCH-FAISS-0467DF?style=for-the-badge" alt="FAISS Search" />
  <img src="https://img.shields.io/badge/OCR-TESSERACT-2E7D32?style=for-the-badge" alt="Tesseract OCR" />
</p>

<p>
  <a href="#-key-features">✨ Features</a> ·
  <a href="#-quick-start">🚀 Quick Start</a> ·
  <a href="#-architecture--workflow">🧠 Architecture</a> ·
  <a href="#️-configuration">⚙️ Configuration</a> ·
  <a href="#-roadmap">🗺 Roadmap</a>
</p>

</div>

---

## 🚀 Overview

**MatriAI** is a vibrant, role-based **Industrial Material Intelligence Platform** designed for steel fabrication, heavy engineering, oil & gas, shipbuilding, and manufacturing teams.

Rather than replacing your ERP, MatriAI sits alongside existing spreadsheets and document folders to turn raw inventory tables, **Bills of Materials (BOMs)**, and **Mill Test Certificates (MTCs)** into:

* **True QC-Aware Usable Stock** (not misleading raw totals)
* **Instant BOM Shortage & Expedite Detection**
* **Citation-Backed Document Intelligence (RAG + OCR)**
* **Chronological Audit Logs & Action Triggers**
* **Automated 3-Stage AI Production Readiness PDF Reports**

---

## ✨ Key Features

| Module | What It Does |
| :--- | :--- |
| **📊 Department Dashboards** | Tailored KPI cards, Plotly gauges, stacked/horizontal charts, and action queues for **Stores**, **QC**, **Production**, and **Planning**. |
| **📦 Smart Inventory Management** | Multi-file Excel/CSV upload with synonym/fuzzy column auto-mapping, manual override, inline editing (`st.data_editor`), lot addition, filtering, and CSV/Excel exports. |
| **🧾 BOM Readiness Analysis** | Multi-file/multi-sheet BOM ingestion with automatic header-row detection, fallback column inference, and `Available` / `Partial` / `Shortage` classification. |
| **📄 Document Intelligence (RAG)** | Extracts and indexes PDFs, spreadsheets, CSVs, and scanned images (with optional OCR). Combines semantic embeddings with TF-IDF keyword fallback. |
| **💬 Embedded Ask Q&A** | Role-tailored quick prompts, source-scope filtering (`All Sources`, `Documents Only`, `Inventory & BOM`), retrieved excerpt inspection, citations, and Markdown export. |
| **📝 Audit Logs** | Automatically logs uploads, lot additions, inline edits, exports, index rebuilds, and workflow runs—plus manual event entries (NCRs, QC Holds, Cycle Counts). |
| **🤖 AI Workflow & PDF Reports** | Runs a 3-stage pipeline (**1. Planning → 2. Generation → 3. Refinement**) with live stage tracking and exports a downloadable **Production Readiness Report (PDF)**. |

---

## 🏭 Role-Based Department Views

Switch departments in the sidebar to adapt KPIs, charts, action tables, and quick Q&A prompts on the fly:

* **🏬 Stores** — Physical stock by bay, reserved vs. free inventory, missing heat/batch numbers, and receiving queues.
* **🔬 Quality Control (QC)** — QC holds, pending inspections, rejected/scrap lots, NCR tracking, and MTC verification.
* **🏭 Production** — Ready-to-cut grades, active work-order blockers, and material release readiness.
* **📋 Planning** — BOM coverage, shortage exposure, expedite priorities, and schedule risk.

---

## 🧮 Usable Stock Formula

MatriAI computes QC-aware usable stock deterministically for every uploaded or edited lot:

$$
\text{usable\_stock} = \max\!\big(0,\; \text{total\_qty} - \text{reserved} - \text{pending\_qc} - \text{qc\_hold} - \text{rejected}\big)
$$

| Status | Condition |
| :--- | :--- |
| 🟢 **Available** | `usable_stock >= 0.99 * total_qty` and `total_qty > 0` |
| 🟡 **Partly blocked** | `0 < usable_stock < 0.99 * total_qty` |
| 🔴 **Unusable** | `total_qty <= 0` or `usable_stock <= 0` |

---

## 🧠 Architecture & Workflow

```mermaid
flowchart LR
    A[Excel / CSV<br/>Inventory & BOM] --> B[Auto-Mapping &<br/>Schema Normalization]
    C[MTCs / Specs<br/>PDF & Scanned Images] --> D[Text Extraction &<br/>Optional OCR]
    D --> E[In-Memory RAG Index<br/>Embeddings + TF-IDF]
    B --> F[Department Dashboards<br/>Stores · QC · Prod · Plan]
    B --> G[Audit Logs]
    E --> H[Ask Q&A +<br/>Groq LLM]
    B --> H
    H --> I[3-Stage AI Workflow<br/>PDF Readiness Report]
```

### 3-Stage AI Workflow
1. **Planning** — Analyzes available inventory, BOM coverage, and indexed document scope.
2. **Generation** — Synthesizes structured findings, shortages, QC holds, and recommended actions.
3. **Refinement** — Iteratively tightens clarity and completeness (configurable `0–2` refinement loops) and compiles a downloadable PDF.

---

## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure your Groq API key (optional for Offline mode)
Set an environment variable:
```bash
export GROQ_API_KEY="your_groq_api_key_here"   # Windows PowerShell: $env:GROQ_API_KEY="your_groq_api_key_here"
```
Or add it to `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

> You can also enter a key directly in the app sidebar or toggle **Offline mode** to explore dashboards, BOM analysis, and exports without calling an LLM.

### 4. Run MatriAI locally
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
.
├── app.py                  # Streamlit UI, CSS theme, role-based dashboards & coordination layer
├── workflow.py             # Ingestion, auto-mapping, BOM analysis, RAG/OCR & Groq LLM pipeline
├── report_pdf.py           # PDF generation for Production Readiness Reports
├── requirements.txt        # Python dependencies
├── .matriai_state/         # Optional local workspace persistence (workspace_state.json)
└── README.md               # Project documentation
```

---

## ⚙️ Configuration

| Sidebar Control | Description |
| :--- | :--- |
| **Department View** | Switches dashboard KPIs, charts, action tables, and quick prompts (`Stores`, `QC`, `Production`, `Planning`). |
| **Model** | Choose from `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, or a custom Groq model ID. |
| **Offline Mode** | Disables external LLM calls while keeping inventory, BOM, TF-IDF search, and exports functional. |
| **Temperature** | Controls LLM wording variance (recommended `0.0–0.2` for factual QC & inventory answers). |
| **Top-k Chunks** | Number of retrieved document excerpts passed into Q&A context (`1–15`). |
| **Chunk Size / Overlap & OCR** | Configurable chunking and Tesseract OCR toggle for scanned PDFs/images. |
| **Persist Workspace Locally** | Saves inventory, BOM, chat, and audit logs to `.matriai_state/workspace_state.json` (single-user local deployments). |

---

## 🗺 Roadmap

- [x] Role-based dashboards for Stores, QC, Production, and Planning
- [x] Smart Excel/CSV auto-mapping, inline lot editing, and BOM shortage analysis
- [x] In-memory RAG indexing (semantic + TF-IDF) with optional OCR and source citations
- [x] Audit log tracking + manual event triggers + CSV/Excel exports
- [x] 3-stage AI Production Readiness PDF report generation
- [ ] Managed PostgreSQL + RBAC / SSO for multi-tenant enterprise teams
- [ ] Persistent vector database (Qdrant / pgvector) for multi-instance cloud hosting
- [ ] Automated read-only ERP connectors & scheduled email/webhook alerts

---

## 📄 License

This project is intended for demonstration, pilot, and internal evaluation. Add your preferred open-source or commercial `LICENSE` file before public distribution.
