"""
workflow.py - Safe, deployable backend & compatibility layer for MatriAI.
Provides table normalization, BOM shortage analysis, hybrid (FAISS semantic +
TF-IDF keyword) RAG index, OCR-aware text extraction, Groq-compatible LLM
client, and 3-stage workflow runner.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GOAL = (
    "Produce a concise Production Readiness Report covering usable stock, "
    "QC holds/rejections, BOM shortages, MTC traceability risks, and immediate actions."
)

INV_LABELS = {
    "grade": "Grade",
    "heat_no": "Heat / Batch #",
    "location": "Storage Location",
    "thickness": "Thickness (mm)",
    "dimensions": "Dimensions",
    "total_qty": "Total Qty",
    "reserved": "Reserved",
    "pending_qc": "Pending QC",
    "qc_hold": "QC Hold",
    "rejected": "Rejected",
}

BOM_LABELS = {
    "grade": "Grade",
    "required_qty": "Required Qty",
    "wo_ref": "WO / Ref",
}

INV_SYNONYMS = {
    "grade": ["grade", "material", "mat_grade", "spec", "alloy", "item"],
    "thickness": ["thickness", "thick", "thk", "mm", "gauge"],
    "dimensions": ["dimensions", "dim", "size", "width_length", "l_w"],
    "heat_no": [
        "heat", "heat_no", "heat no", "heat #", "heat_number",
        "heat number", "mill_heat", "batch", "batch_no", "lot", "lot_no", "cast",
    ],
    "location": ["location", "loc", "bay", "store", "warehouse", "bin"],
    "total_qty": ["total_qty", "qty", "quantity", "stock", "on_hand", "total"],
    "reserved": ["reserved", "res", "allocated", "committed"],
    "pending_qc": ["pending_qc", "pqc", "awaiting_qc", "inspection"],
    "qc_hold": ["qc_hold", "hold", "quarantine", "ncr"],
    "rejected": ["rejected", "reject", "scrap", "defective"],
}

BOM_SYNONYMS = {
    "grade": ["grade", "material", "mat_grade", "spec", "item"],
    "required_qty": ["required_qty", "req_qty", "qty_req", "required", "qty", "demand"],
    "wo_ref": ["wo", "wo_ref", "work_order", "order", "ref", "tag"],
}

INV_FUZZY_ORDER = list(INV_SYNONYMS.keys())
BOM_FUZZY_ORDER = list(BOM_SYNONYMS.keys())


class DataError(Exception):
    pass


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    pass



CARE_KEYWORDS = ("fragile", "coated", "mirror", "glass", "ceramic", "thin", "foil", "care")


def requires_handle_with_care(row: dict[str, Any] | pd.Series) -> bool:
    """Return True when a material lot requires Handle with Care signage."""
    flag = str(row.get("handle_with_care", "")).strip().lower()
    if flag in {"1", "true", "yes", "y", "care", "handle with care"}:
        return True
    text = " ".join(
        str(row.get(col, "")).lower()
        for col in ("grade", "dimensions", "location", "qc_notes", "handling")
    )
    if any(k in text for k in CARE_KEYWORDS):
        return True
    try:
        thickness = float(row.get("thickness", 0) or 0)
    except Exception:
        thickness = 0.0
    return 0.0 < thickness <= 2.0


def fmt_num(val: Any) -> str:
    try:
        f = float(val)
        if abs(f) >= 1_000_000:
            return f"{f/1_000_000:.2f}M"
        if abs(f) >= 1_000:
            return f"{f:,.0f}"
        return f"{f:.2f}".rstrip("0").rstrip(".")
    except Exception:
        return str(val)


# --------------------------------------------------------------------- OCR
def ocr_available() -> tuple[bool, str]:
    """True only if both the pytesseract package AND the tesseract binary work."""
    try:
        import pytesseract
    except Exception:
        return False, "pytesseract not installed"
    try:
        ver = pytesseract.get_tesseract_version()
        return True, f"Tesseract {ver}"
    except Exception:
        return False, "Tesseract engine not found (install tesseract-ocr)"


# -------------------------------------------------------------- embeddings
def get_embedder(name: str):
    """Load a fastembed ONNX model. Returns None if unavailable (TF-IDF fallback)."""
    try:
        from fastembed import TextEmbedding
        return TextEmbedding(model_name=name)
    except Exception:
        return None


def default_embed_fn(embedder=None):
    """Return a function that embeds texts into L2-normalised float32 vectors."""
    if embedder is None:
        return None

    def _embed(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = np.array(list(embedder.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    return _embed


# ------------------------------------------------------------ table helpers
def list_excel_sheets(name: str, data: bytes) -> list[str]:
    low = name.lower()
    if low.endswith((".xlsx", ".xlsm", ".xls")):
        xls = pd.ExcelFile(io.BytesIO(data))
        return list(xls.sheet_names)
    return []


def _read_single_table(name: str, data: bytes, header_row: int, sheet_name: str | None = None) -> pd.DataFrame:
    low = name.lower()
    if low.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data), header=header_row)
    else:
        xls = pd.ExcelFile(io.BytesIO(data))
        sheet = sheet_name if (sheet_name and sheet_name in xls.sheet_names) else xls.sheet_names[0]
        df = pd.read_excel(xls, sheet_name=sheet, header=header_row)
    df = df.dropna(how="all").copy()
    df["source_file"] = name
    return df


def combine_tables(
    files: list[tuple[str, bytes]],
    header_row: int = 0,
    sheet_name: str | None = None,
) -> pd.DataFrame:
    if not files:
        raise DataError("No files provided.")
    frames = []
    for name, data in files:
        try:
            frames.append(_read_single_table(name, data, header_row, sheet_name=sheet_name))
        except Exception as exc:
            raise DataError(f"Failed to read {name}: {exc}") from exc
    return pd.concat(frames, ignore_index=True)


def auto_map_columns(columns: list[str], synonyms: dict[str, list[str]], order: list[str]) -> dict[str, str]:
    lower_map = {str(c).strip().lower(): c for c in columns}
    mapped: dict[str, str] = {}
    for field_name in order:
        candidates = synonyms.get(field_name, [])
        for cand in candidates:
            if cand in lower_map:
                mapped[field_name] = lower_map[cand]
                break
        if field_name not in mapped:
            for col in columns:
                lc = str(col).lower()
                if any(cand in lc for cand in candidates):
                    mapped[field_name] = col
                    break
    return mapped


def normalize_inventory(raw: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    warns: list[str] = []
    out = pd.DataFrame()
    for target, src in mapping.items():
        if src in raw.columns:
            out[target] = raw[src]
    if "grade" not in out.columns:
        out["grade"] = raw.iloc[:, 0].astype(str)
        warns.append("Grade column not mapped; defaulted to first column.")
    if "total_qty" not in out.columns:
        out["total_qty"] = 0.0
        warns.append("Total quantity column not mapped; defaulted to 0.")
    for c in ["thickness", "total_qty", "reserved", "pending_qc", "qc_hold", "rejected"]:
        if c not in out.columns:
            out[c] = 0.0
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    for c in ["grade", "dimensions", "heat_no", "location"]:
        if c not in out.columns:
            out[c] = "Main Store" if c == "location" else ""
        out[c] = out[c].fillna("").astype(str).str.strip()
    out["usable_stock"] = (
        out["total_qty"] - out["reserved"] - out["pending_qc"] - out["qc_hold"] - out["rejected"]
    ).clip(lower=0.0)
    out["stock_status"] = np.where(
        out["usable_stock"] <= 0,
        "Unusable",
        np.where(out["usable_stock"] < out["total_qty"] * 0.99, "Partly blocked", "Available"),
    )
    return out, warns


def normalize_bom(raw: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    warns: list[str] = []
    out = pd.DataFrame()
    for target, src in mapping.items():
        if src in raw.columns:
            out[target] = raw[src]
    if "grade" not in out.columns or "required_qty" not in out.columns:
        raise DataError("BOM requires both a Grade and Required Qty mapping.")
    out["grade"] = out["grade"].fillna("").astype(str).str.strip()
    out["required_qty"] = pd.to_numeric(out["required_qty"], errors="coerce").fillna(0.0)
    if "wo_ref" not in out.columns:
        out["wo_ref"] = [f"WO-{i+1}" for i in range(len(out))]
        warns.append("WO/Ref not mapped; generated sequential references.")
    return out, warns


def analyze_bom(inv: pd.DataFrame, bom: pd.DataFrame) -> pd.DataFrame:
    avail_by_grade = inv.groupby("grade", as_index=False)["usable_stock"].sum()
    avail_map = dict(zip(avail_by_grade["grade"].str.lower(), avail_by_grade["usable_stock"]))
    rows = []
    for _, r in bom.iterrows():
        g = str(r.get("grade", "")).strip()
        req = float(r.get("required_qty", 0.0) or 0.0)
        avail = float(avail_map.get(g.lower(), 0.0))
        shortage = max(0.0, req - avail)
        if avail >= req and req > 0:
            status = "Available"
        elif avail > 0:
            status = "Partial"
        else:
            status = "Shortage"
        rows.append(
            {
                "WO / Ref": r.get("wo_ref", ""),
                "Grade": g,
                "Required Qty": req,
                "Usable Stock": avail,
                "Shortage": shortage,
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


def inventory_kpis(inv: pd.DataFrame) -> dict[str, float]:
    return {
        "total_qty": float(pd.to_numeric(inv.get("total_qty", 0), errors="coerce").fillna(0).sum()),
        "total_lines": float(len(inv)),
        "usable_stock": float(pd.to_numeric(inv.get("usable_stock", 0), errors="coerce").fillna(0).sum()),
        "reserved": float(pd.to_numeric(inv.get("reserved", 0), errors="coerce").fillna(0).sum()),
        "pending_qc": float(pd.to_numeric(inv.get("pending_qc", 0), errors="coerce").fillna(0).sum()),
        "qc_hold": float(pd.to_numeric(inv.get("qc_hold", 0), errors="coerce").fillna(0).sum()),
        "rejected": float(pd.to_numeric(inv.get("rejected", 0), errors="coerce").fillna(0).sum()),
    }


# ------------------------------------------------------- text extraction/OCR
def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    step = max(100, chunk_size - max(0, overlap))
    return [clean[i : i + chunk_size] for i in range(0, len(clean), step)]


_MIN_PDF_TEXT_CHARS = 40  # below this, a PDF page is treated as scanned


def _ocr_image(img, lang: str) -> str:
    import pytesseract
    from PIL import ImageOps

    img = ImageOps.exif_transpose(img)          # respect phone-photo rotation
    img = img.convert("L")                      # grayscale
    img = ImageOps.autocontrast(img)            # improve faint scans
    if max(img.size) < 1600:
        scale = 1600 / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    return pytesseract.image_to_string(img, lang=lang, config="--psm 6")


def _ocr_pdf_page(data: bytes, page_no: int, lang: str, dpi: int = 200) -> str:
    """Rasterize one PDF page with PyMuPDF (no poppler needed) and OCR it."""
    import fitz  # PyMuPDF
    from PIL import Image

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        pix = doc[page_no].get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()
    return _ocr_image(img, lang)


def extract_chunks(
    files: list[tuple[str, bytes]],
    chunk_size: int = 1000,
    overlap: int = 150,
    header_row: int = 0,
    ocr: bool = False,
    ocr_lang: str = "eng",
    progress: Callable[[str], None] | None = None,
    max_ocr_pages: int = 60,
) -> tuple[list[dict[str, Any]], list[str]]:
    chunks: list[dict[str, Any]] = []
    warns: list[str] = []
    ocr_pages_used = 0

    for name, data in files:
        if progress:
            progress(f"Reading {name}...")
        low = name.lower()
        text = ""

        if low.endswith(".pdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(data))
                page_texts: list[str] = []
                scanned_pages = 0
                for pno, page in enumerate(reader.pages):
                    t = (page.extract_text() or "").strip()
                    if len(t) < _MIN_PDF_TEXT_CHARS:
                        if ocr:
                            if ocr_pages_used >= max_ocr_pages:
                                warns.append(
                                    f"OCR page limit ({max_ocr_pages}) reached; "
                                    f"remaining scanned pages in {name} were skipped."
                                )
                                break
                            if progress:
                                progress(f"OCR {name} - page {pno + 1}/{len(reader.pages)}...")
                            try:
                                t = _ocr_pdf_page(data, pno, ocr_lang).strip()
                                ocr_pages_used += 1
                                scanned_pages += 1
                            except Exception as exc:
                                warns.append(f"OCR failed on {name} page {pno + 1}: {exc}")
                        else:
                            scanned_pages += 1
                    page_texts.append(t)
                text = "\n".join(page_texts)
                if not ocr and scanned_pages:
                    warns.append(
                        f"{name}: {scanned_pages} page(s) have no selectable text "
                        f"(likely scanned). Enable OCR in the sidebar and rebuild."
                    )
                if not text.strip():
                    warns.append(f"No text could be extracted from {name}.")
            except Exception as exc:
                warns.append(f"PDF read warning for {name}: {exc}")

        elif low.endswith((".csv", ".xlsx", ".xlsm", ".xls")):
            try:
                df = _read_single_table(name, data, header_row)
                text = df.to_string(index=False)
            except Exception as exc:
                warns.append(f"Table read warning for {name}: {exc}")

        else:  # images
            if ocr:
                try:
                    from PIL import Image

                    if progress:
                        progress(f"OCR {name}...")
                    img = Image.open(io.BytesIO(data))
                    n_frames = getattr(img, "n_frames", 1)
                    parts = []
                    for fno in range(min(n_frames, 20)):
                        img.seek(fno)
                        parts.append(_ocr_image(img.copy(), ocr_lang))
                    text = "\n".join(parts)
                    if not text.strip():
                        warns.append(f"OCR found no text in {name}.")
                except Exception as exc:
                    warns.append(f"OCR unavailable for {name}: {exc}")
            else:
                warns.append(f"Skipped image {name} (OCR disabled).")

        for i, part in enumerate(_chunk_text(text, chunk_size, overlap)):
            chunks.append({"label": f"{name}#c{i+1}", "text": part})
    return chunks, warns


# --------------------------------------------------------------- RAG index
@dataclass
class SimpleIndex:
    chunks: list[dict[str, Any]]
    n_files: int
    vectorizer: TfidfVectorizer | None = None
    matrix: Any = None
    embed_fn: Any = None
    embeddings: Any = None
    faiss_index: Any = None

    @property
    def mode(self) -> str:
        if self.embeddings is not None and self.faiss_index is not None:
            return "Semantic (FAISS) + keyword"
        if self.embeddings is not None:
            return "Semantic (NumPy) + keyword"
        return "Keyword (TF-IDF)"

    def search(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        kw = None
        if self.vectorizer is not None and self.matrix is not None:
            kw = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()

        ranked: list[tuple[int, float]] = []
        if self.embed_fn is not None and self.embeddings is not None:
            q = self.embed_fn([query]).astype(np.float32)
            n = len(self.chunks)
            k = min(n, max(top_k * 4, 20))
            if self.faiss_index is not None:
                dist, ids = self.faiss_index.search(q, k)
                cand = [(int(i), float(s)) for i, s in zip(ids[0], dist[0]) if i >= 0]
            else:
                sims = self.embeddings @ q[0]
                top = np.argsort(sims)[::-1][:k]
                cand = [(int(i), float(sims[i])) for i in top]

            scores: dict[int, float] = {}
            for i, sem in cand:
                kwv = float(kw[i]) if kw is not None else 0.0
                scores[i] = 0.7 * sem + 0.3 * kwv
            if kw is not None:
                for i in np.argsort(kw)[::-1][:top_k]:
                    i = int(i)
                    if kw[i] > 0 and i not in scores:
                        sem = float(self.embeddings[i] @ q[0])
                        scores[i] = 0.7 * sem + 0.3 * float(kw[i])
            ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        elif kw is not None:
            ranked = [(int(i), float(kw[i])) for i in np.argsort(kw)[::-1][:top_k]]

        out = []
        for i, sc in ranked:
            item = dict(self.chunks[i])
            item["score"] = float(sc)
            out.append(item)
        return out


def build_index(chunks: list[dict[str, Any]], embed_fn=None, progress=None) -> SimpleIndex:
    if not chunks:
        return SimpleIndex(chunks=[], n_files=0)
    files = {str(c.get("label", "")).split("#")[0] for c in chunks}
    texts = [str(c.get("text", "")) for c in chunks]

    vec = TfidfVectorizer(stop_words="english", max_features=4096)
    mat = vec.fit_transform(texts)
    index = SimpleIndex(chunks=chunks, n_files=len(files), vectorizer=vec, matrix=mat)

    if embed_fn is not None:
        try:
            parts, batch = [], 64
            for s in range(0, len(texts), batch):
                parts.append(embed_fn(texts[s : s + batch]))
                if progress:
                    progress(min(1.0, (s + batch) / len(texts)))
            emb = np.vstack(parts).astype(np.float32)
            index.embed_fn = embed_fn
            index.embeddings = emb
            try:
                import faiss
                fi = faiss.IndexFlatIP(emb.shape[1])
                fi.add(emb)
                index.faiss_index = fi
            except Exception:
                index.faiss_index = None
        except Exception:
            index.embed_fn, index.embeddings, index.faiss_index = None, None, None

    if progress:
        progress(1.0)
    return index


# --------------------------------------------------------------- LLM client
@dataclass
class LLMClient:
    model: str
    keys: list[tuple[str, str]]
    temperature: float = 0.2
    endpoint: str = "https://api.groq.com/openai/v1/chat/completions"

    @property
    def configured(self) -> bool:
        return any(bool(k and k.strip()) for _, k in self.keys)

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 900) -> str:
        if not self.configured:
            raise LLMUnavailable("No Groq API key configured.")
        last_err = ""
        for label, key in self.keys:
            if not key or not key.strip():
                continue
            try:
                resp = requests.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {key.strip()}", "Content-Type": "application/json"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": self.temperature,
                        "max_tokens": max_tokens,
                    },
                    timeout=45,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
                last_err = f"{label}: HTTP {resp.status_code}"
            except Exception as exc:
                last_err = f"{label}: {exc}"
        raise LLMError(last_err or "Groq request failed.")


def answer_from_context(llm: LLMClient, question: str, hits: list[dict[str, Any]]) -> str:
    ctx = "\n\n".join(f"[{h.get('label', 'Doc')}] {h.get('text', '')[:600]}" for h in hits[:6])
    return llm.chat(
        [
            {"role": "system", "content": "Answer strictly using the provided document excerpts. Cite labels."},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
        ]
    )


def answer_any_question(
    llm: LLMClient,
    question: str,
    hits: list[dict[str, Any]],
    inventory: pd.DataFrame | None = None,
    bom: pd.DataFrame | None = None,
) -> str:
    parts = []
    if inventory is not None and len(inventory) > 0:
        k = inventory_kpis(inventory)
        parts.append(f"Inventory KPIs: {k}")
    if bom is not None and len(bom) > 0:
        parts.append(f"BOM lines: {len(bom)}")
    if hits:
        parts.append("Doc excerpts:\n" + "\n".join(f"- [{h.get('label')}] {str(h.get('text', ''))[:400]}" for h in hits[:5]))
    context = "\n\n".join(parts) if parts else "No structured data or documents loaded."
    return llm.chat(
        [
            {"role": "system", "content": "You are MatriAI, a manufacturing inventory & quality assistant."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
    )


# ----------------------------------------------------------------- workflow
@dataclass
class WorkflowInputs:
    inventory: pd.DataFrame | None = None
    bom: pd.DataFrame | None = None
    index: SimpleIndex | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class WorkflowContext:
    goal: str
    stage_status: dict[str, str]
    final_report: str


def _n(v: float) -> str:
    return f"{int(v):,}" if float(v) == int(v) else f"{v:,.2f}"


def build_structured_draft(goal: str, inputs: "WorkflowInputs") -> str:
    """Deterministic Markdown report built only from computed figures."""
    inv, bom = inputs.inventory, inputs.bom
    doc_count = len(inputs.index.chunks) if inputs.index is not None else 0
    L: list[str] = [f"**Objective:** {goal}", ""]
    actions: list[str] = []
    k: dict[str, float] = {}
    res = None
    if inv is not None and len(inv) > 0:
        k = inventory_kpis(inv)
    if inv is not None and bom is not None and len(inv) > 0 and len(bom) > 0:
        res = analyze_bom(inv, bom)

    L.append("## Executive Summary")
    if k:
        t = k["total_qty"] or 0.0
        blocked = k["reserved"] + k["pending_qc"] + k["qc_hold"] + k["rejected"]
        L.append(f"- Usable stock is **{_n(k['usable_stock'])}** of **{_n(t)}** total ({(k['usable_stock']/t*100 if t else 0):.1f}%).")
        L.append(f"- Quantity blocked by reservation or QC status: **{_n(blocked)}**.")
    else:
        L.append("- No inventory data loaded.")
    if res is not None:
        nshort = int((res["Status"] != "Available").sum())
        L.append(f"- BOM lines fully covered: **{len(res) - nshort} of {len(res)}**; not fully covered: **{nshort}**.")
    elif bom is not None:
        L.append(f"- BOM loaded ({len(bom)} lines) but no inventory to compare against.")
    L.append("")

    L.append("## Inventory Position")
    if k:
        L += ["| Indicator | Quantity |", "|---|---|",
              f"| Inventory lines | {_n(k['total_lines'])} |",
              f"| Total quantity | {_n(k['total_qty'])} |",
              f"| Usable quantity | {_n(k['usable_stock'])} |",
              f"| Reserved | {_n(k['reserved'])} |"]
    else:
        L.append("No inventory data available.")
    L.append("")

    L.append("## QC Holds and Rejections")
    if k:
        L += ["| Category | Quantity |", "|---|---|",
              f"| Pending QC | {_n(k['pending_qc'])} |",
              f"| QC hold | {_n(k['qc_hold'])} |",
              f"| Rejected | {_n(k['rejected'])} |"]
        if k["qc_hold"] > 0:
            actions.append("Review and disposition lots on QC hold to release usable stock.")
        if k["pending_qc"] > 0:
            actions.append("Expedite inspection of lots pending QC.")
        if k["rejected"] > 0:
            actions.append("Segregate and dispose of or return rejected material per procedure.")
    else:
        L.append("No QC data available.")
    L.append("")

    L.append("## BOM Coverage and Shortages")
    if res is not None:
        short = res[res["Status"] != "Available"].sort_values("Shortage", ascending=False)
        if short.empty:
            L.append("All BOM lines are covered by usable stock of the matching grade.")
        else:
            L += ["| WO / Ref | Grade | Required | Usable | Shortage | Status |", "|---|---|---|---|---|---|"]
            for _, r in short.head(15).iterrows():
                L.append(f"| {r['WO / Ref']} | {r['Grade']} | {_n(r['Required Qty'])} | {_n(r['Usable Stock'])} | {_n(r['Shortage'])} | {r['Status']} |")
            if len(short) > 15:
                L.append(f"\nShowing 15 of {len(short)} lines; see Appendix B for the full list.")
            actions.append("Raise purchase or expedite requests for shortage grades.")
    else:
        L.append("BOM coverage could not be calculated (inventory and BOM are both required).")
    L.append("")

    L.append("## Traceability and Documents")
    L.append(f"- Indexed document chunks available for retrieval: **{doc_count}**.")
    if inputs.warnings:
        for w in inputs.warnings[:5]:
            L.append(f"- Data warning: {w}")
    L.append("")

    L.append("## Recommended Actions")
    if not actions:
        actions.append("No blocking issues detected from the supplied data; confirm against source records.")
    for i, a in enumerate(actions, 1):
        L.append(f"{i}. {a}")
    return "\n".join(L)


def run_workflow(
    goal: str,
    inputs: WorkflowInputs,
    llm: LLMClient | None,
    top_k: int = 6,
    max_refinements: int = 1,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> WorkflowContext:
    status = {"planning": "running", "generation": "pending", "refinement": "pending"}
    if on_progress:
        on_progress({"stage": "planning", "state": "running", "progress": 0.15, "message": "Planning analysis..."})
    status["planning"] = "done"

    if on_progress:
        on_progress({"stage": "generation", "state": "running", "progress": 0.5, "message": "Generating report..."})
    status["generation"] = "running"
    verified_draft = build_structured_draft(goal, inputs)
    draft = verified_draft
    if llm is not None:
        try:
            draft = llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a manufacturing quality and planning engineer. Write a production "
                            "readiness report in Markdown with these sections, in order: "
                            "## Executive Summary, ## Inventory Position, ## QC Holds and Rejections, "
                            "## BOM Coverage and Shortages, ## Traceability and Documents, "
                            "## Risks, ## Recommended Actions. "
                            "Use ONLY the numbers given; do not invent, recalculate or round differently. "
                            "If data for a section is missing, say so. Use Markdown tables where helpful. "
                            "Do not use emojis. Do not add a title heading."
                        ),
                    },
                    {"role": "user", "content": f"Goal: {goal}\n\nVerified data:\n{verified_draft}"},
                ],
                max_tokens=1800,
            )
        except Exception as exc:
            draft += f"\n> Note: narrative generated offline (LLM unavailable: {exc})\n"
    status["generation"] = "done"

    if max_refinements == 0 or llm is None:
        status["refinement"] = "skipped"
    else:
        status["refinement"] = "running"
        for loop_idx in range(max_refinements):
            if on_progress:
                prog = 0.70 + 0.25 * ((loop_idx + 1) / max_refinements)
                on_progress({"stage": "refinement", "state": "running", "progress": prog, "message": f"Refining report (pass {loop_idx + 1}/{max_refinements})..."})
            try:
                draft = llm.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are a senior manufacturing QA reviewer. Refine the draft report below "
                                "against the verified numbers. Ensure all figures match exactly, remove vague "
                                "filler, sharpen immediate actions with owner/department context, and keep the "
                                "exact Markdown section order without emojis or invented numbers."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Verified data:\n{verified_draft}\n\nDraft report to refine:\n{draft}",
                        },
                    ],
                    max_tokens=1800,
                )
            except Exception as exc:
                draft += f"\n> Note: refinement pass {loop_idx + 1} skipped ({exc})\n"
                break
        status["refinement"] = "done"

    if on_progress:
        on_progress({"stage": "refinement", "state": status["refinement"], "progress": 1.0, "message": "Complete."})
    return WorkflowContext(goal=goal, stage_status=status, final_report=draft)
