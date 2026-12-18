"""
workflow.py - MatriAI logic layer (NO Streamlit import, so it can be tested alone).

Sections
  1. Data layer     : file reading, column mapping, usable stock, BOM analysis
  2. RAG layer      : text extraction, chunking, embeddings, FAISS build/retrieval
  3. LLM layer      : Groq client with retry, exponential backoff, key fallback
  4. Workflow       : WorkflowContext + Planning -> Generation -> Refinement
  5. Export helpers : Markdown / Excel report

Rules honoured everywhere:
  * Quantities are computed in pandas only. The LLM plans, retrieves, writes, reviews.
  * Heavy libraries (faiss, sentence-transformers, pypdf, groq) are imported lazily.
  * API keys and the model name arrive as plain arguments (app.py reads st.secrets).
"""
from __future__ import annotations

import io
import json
import random
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

NOT_FOUND = "Not found in the uploaded documents."


class DataError(Exception):
    """Problem with user-supplied data (missing columns, unreadable file...)."""


# =============================================================================
# 1. DATA LAYER
# =============================================================================
INV_SYNONYMS = {
    "grade": ["material grade", "grade", "material", "spec", "material spec", "specification"],
    "thickness": ["thickness", "thk", "thickness mm", "t"],
    "dimensions": ["dimensions", "dimension", "size", "dim", "length x width", "lxw"],
    "heat_no": ["heat no", "heat number", "heat batch", "heat batch no", "batch no",
                "batch number", "heat", "batch", "lot no", "heat no batch no"],
    "total_qty": ["total qty", "total quantity", "quantity", "qty", "total", "stock qty",
                  "received qty"],
    "reserved_qty": ["reserved", "reserved qty", "reserved quantity", "allocated"],
    "pending_qc_qty": ["pending qc", "pending qc qty", "pending inspection", "qc pending",
                       "under inspection"],
    "qc_hold_qty": ["qc hold", "qc hold qty", "hold", "on hold", "hold qty"],
    "rejected_qty": ["rejected", "rejected qty", "rejection", "reject qty", "rejected quantity"],
    "location": ["location", "storage location", "store location", "bin", "rack", "storage"],
}
INV_FUZZY_ORDER = ["reserved_qty", "pending_qc_qty", "qc_hold_qty", "rejected_qty", "heat_no",
                   "location", "dimensions", "thickness", "grade", "total_qty"]
INV_LABELS = {
    "grade": "Material Grade", "thickness": "Thickness", "dimensions": "Dimensions",
    "heat_no": "Heat/Batch No", "total_qty": "Total Qty", "reserved_qty": "Reserved Qty",
    "pending_qc_qty": "Pending QC Qty", "qc_hold_qty": "QC Hold Qty",
    "rejected_qty": "Rejected Qty", "location": "Location",
}
INV_REQUIRED = ["grade", "total_qty"]
INV_QTY = ["total_qty", "reserved_qty", "pending_qc_qty", "qc_hold_qty", "rejected_qty"]

BOM_SYNONYMS = {
    "item": ["item", "description", "item description", "part", "part no", "item no", "mark"],
    "grade": ["material grade", "grade", "material", "spec", "specification"],
    "thickness": ["thickness", "thk", "thickness mm", "t"],
    "dimensions": ["dimensions", "dimension", "size", "dim"],
    "required_qty": ["required qty", "required quantity", "qty", "quantity", "bom qty", "req qty"],
}
BOM_FUZZY_ORDER = ["required_qty", "thickness", "dimensions", "grade", "item"]
BOM_LABELS = {"item": "Item", "grade": "Material Grade", "thickness": "Thickness",
              "dimensions": "Dimensions", "required_qty": "Required Qty"}
BOM_REQUIRED = ["grade", "required_qty"]


def _norm_header(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def read_tables(name: str, data: bytes, header_row: int = 0) -> dict[str, pd.DataFrame]:
    """Read a CSV/Excel upload into {sheet_name: DataFrame}. Raises DataError."""
    lower = name.lower()
    try:
        if lower.endswith((".csv", ".txt")):
            try:
                df = pd.read_csv(io.BytesIO(data), header=header_row)
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(data), header=header_row, encoding="latin-1")
            tables = {"CSV": df}
        elif lower.endswith((".xlsx", ".xlsm", ".xls")):
            tables = pd.read_excel(io.BytesIO(data), sheet_name=None, header=header_row)
        else:
            raise DataError(f"Unsupported file type: {name}. Use CSV or Excel.")
    except DataError:
        raise
    except Exception as exc:
        raise DataError(f"Could not read {name}: {exc}") from exc
    out: dict[str, pd.DataFrame] = {}
    for sheet, df in tables.items():
        df = df.dropna(how="all").dropna(axis=1, how="all").copy()
        if df.empty:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        out[str(sheet)] = df.reset_index(drop=True)
    if not out:
        raise DataError(f"{name} contains no data.")
    return out


def combine_tables(files: list[tuple[str, bytes]], header_row: int = 0) -> pd.DataFrame:
    """Read several files, stack every sheet into one DataFrame (adds source_file)."""
    frames = []
    for name, data in files:
        for sheet, df in read_tables(name, data, header_row).items():
            df = df.copy()
            df["source_file"] = f"{name}:{sheet}"
            frames.append(df)
    if not frames:
        raise DataError("No data found in the uploaded files.")
    return pd.concat(frames, ignore_index=True, sort=False)


def auto_map_columns(columns: list[str], synonyms: dict, fuzzy_order: list[str]) -> dict[str, str]:
    """Map canonical field -> source column. Exact synonym match first, then token match."""
    norm = {c: _norm_header(c) for c in columns}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for fld, syns in synonyms.items():
        ns = {_norm_header(s) for s in syns}
        for c in columns:
            if c not in used and norm[c] in ns:
                mapping[fld] = c
                used.add(c)
                break
    for fld in fuzzy_order:
        if fld in mapping or fld not in synonyms:
            continue
        tok_sets = [set(_norm_header(s).split()) for s in synonyms[fld] if len(_norm_header(s)) > 2]
        for c in columns:
            if c in used:
                continue
            ht = set(norm[c].split())
            if any(t and t <= ht for t in tok_sets):
                mapping[fld] = c
                used.add(c)
                break
    return mapping


def _to_num(s: pd.Series) -> pd.Series:
    txt = s.astype(str).str.replace(",", "", regex=False)
    return pd.to_numeric(txt.str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")


def _clean_text(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().replace({"nan": "", "None": "", "NaN": ""})


def fmt_num(x: Any) -> str:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    if np.isnan(f):
        return "-"
    if f.is_integer():
        return str(int(f))
    return f"{f:.3f}".rstrip("0").rstrip(".")


def normalize_inventory(df: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Return (inventory with canonical columns + Usable Stock, warnings)."""
    missing = [INV_LABELS[f] for f in INV_REQUIRED if f not in mapping]
    if missing:
        raise DataError("Inventory is missing required column(s): " + ", ".join(missing)
                        + ". Use the column-mapping controls to select them.")
    warnings: list[str] = []
    out = pd.DataFrame(index=df.index)
    for fld in ["grade", "dimensions", "heat_no", "location"]:
        out[fld] = _clean_text(df[mapping[fld]]) if fld in mapping else ""
    if "thickness" in mapping:
        out["thickness"] = _to_num(df[mapping["thickness"]])
    else:
        out["thickness"] = np.nan
    for fld in INV_QTY:
        if fld in mapping:
            raw = df[mapping[fld]]
            num = _to_num(raw)
            bad = int((raw.notna() & num.isna() & raw.astype(str).str.strip().ne("")).sum())
            if bad:
                warnings.append(f"{bad} non-numeric value(s) in '{mapping[fld]}' were treated as 0.")
            out[fld] = num.fillna(0.0)
        else:
            out[fld] = 0.0
            if fld != "total_qty":
                warnings.append(f"No column mapped for {INV_LABELS[fld]}; assumed 0.")
    raw_usable = (out["total_qty"] - out["reserved_qty"] - out["pending_qc_qty"]
                  - out["qc_hold_qty"] - out["rejected_qty"])
    neg = int((raw_usable < 0).sum())
    if neg:
        warnings.append(f"{neg} line(s) had blocked quantities above total stock; usable stock set to 0.")
    out["usable_stock"] = raw_usable.clip(lower=0)
    blocked = out["pending_qc_qty"] + out["qc_hold_qty"]
    out["stock_status"] = np.where(
        out["usable_stock"] <= 0, "Unusable",
        np.where(blocked > 0, "Partly blocked", "Available"))
    if "source_file" in df.columns:
        out["source_file"] = df["source_file"]
    blank_grade = int((out["grade"] == "").sum())
    if blank_grade:
        warnings.append(f"{blank_grade} inventory line(s) have no material grade and cannot be matched.")
        out = out[out["grade"] != ""]
    if out.empty:
        raise DataError("Inventory has no usable rows after cleaning.")
    return out.reset_index(drop=True), warnings


def normalize_bom(df: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    missing = [BOM_LABELS[f] for f in BOM_REQUIRED if f not in mapping]
    if missing:
        raise DataError("BOM is missing required column(s): " + ", ".join(missing) + ".")
    warnings: list[str] = []
    out = pd.DataFrame(index=df.index)
    out["item"] = _clean_text(df[mapping["item"]]) if "item" in mapping else ""
    out["grade"] = _clean_text(df[mapping["grade"]])
    out["thickness"] = _to_num(df[mapping["thickness"]]) if "thickness" in mapping else np.nan
    out["dimensions"] = _clean_text(df[mapping["dimensions"]]) if "dimensions" in mapping else ""
    raw = df[mapping["required_qty"]]
    num = _to_num(raw)
    bad = int((raw.notna() & num.isna()).sum())
    if bad:
        warnings.append(f"{bad} BOM line(s) had a non-numeric quantity and were treated as 0.")
    out["required_qty"] = num.fillna(0.0)
    out = out[out["grade"] != ""]
    if out.empty:
        raise DataError("BOM has no usable rows (every line needs a material grade).")
    return out.reset_index(drop=True), warnings


def _key_grade(s: str) -> str:
    t = re.sub(r"\b(GRADE|GRD|GR)\b\.?", " ", str(s).upper())
    return re.sub(r"[^A-Z0-9]", "", t)


def _key_dims(s: str) -> str:
    t = str(s).upper().replace("\u00d7", "X").replace("*", "X").replace("MM", "")
    return re.sub(r"[^A-Z0-9.]", "", t)


def analyze_bom(inventory: pd.DataFrame, bom: pd.DataFrame) -> pd.DataFrame:
    """Match BOM lines against usable stock in order; stock is never double counted."""
    inv = inventory.copy()
    inv["_g"] = inv["grade"].map(_key_grade)
    inv["_d"] = inv["dimensions"].map(_key_dims)
    remaining = inv["usable_stock"].astype(float).copy()
    rows = []
    for i, line in bom.reset_index(drop=True).iterrows():
        mask = inv["_g"] == _key_grade(line["grade"])
        if pd.notna(line["thickness"]):
            mask &= (inv["thickness"] - line["thickness"]).abs() < 0.01
        if _key_dims(line["dimensions"]):
            mask &= inv["_d"] == _key_dims(line["dimensions"])
        cand = inv[mask]
        required = float(line["required_qty"])
        need = required
        picks = []
        for idx in remaining[cand.index].sort_values(ascending=False).index:
            if need <= 1e-9:
                break
            avail = float(remaining[idx])
            if avail <= 0:
                continue
            take = min(avail, need)
            remaining[idx] -= take
            need -= take
            r = inv.loc[idx]
            picks.append(f"{r['heat_no'] or 'n/a'} @ {r['location'] or 'n/a'} ({fmt_num(take)})")
        allocated = required - max(need, 0.0)
        shortage = max(need, 0.0)
        if required <= 0 or shortage <= 1e-9:
            status = "Available"
        elif allocated > 0:
            status = "Partial"
        else:
            status = "Shortage"
        rows.append({
            "Line": i + 1, "Item": line["item"], "Grade": line["grade"],
            "Thickness": line["thickness"], "Dimensions": line["dimensions"],
            "Required": required, "Allocated": allocated, "Shortage": shortage,
            "Status": status, "Issue From": "; ".join(picks) if picks else "-",
            "Blocked in QC": float((cand["pending_qc_qty"] + cand["qc_hold_qty"]).sum()),
        })
    return pd.DataFrame(rows)


def inventory_kpis(inv: pd.DataFrame) -> dict[str, float]:
    return {
        "total_lines": float(len(inv)),
        "total_qty": float(inv["total_qty"].sum()),
        "reserved": float(inv["reserved_qty"].sum()),
        "pending_qc": float(inv["pending_qc_qty"].sum()),
        "qc_hold": float(inv["qc_hold_qty"].sum()),
        "rejected": float(inv["rejected_qty"].sum()),
        "usable_stock": float(inv["usable_stock"].sum()),
    }


def df_to_md(df: pd.DataFrame, max_rows: int = 25) -> str:
    if df is None or df.empty:
        return "_(no rows)_"
    shown = df.head(max_rows)
    cols = [str(c) for c in shown.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in shown.iterrows():
        cells = [fmt_num(v) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)
                 for v in r.tolist()]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_(showing {max_rows} of {len(df)} rows)_")
    return "\n".join(lines)


# =============================================================================
# 2. RAG LAYER
# =============================================================================
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    size = max(200, int(size))
    overlap = max(0, min(int(overlap), size // 2))
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
MIN_TEXT_CHARS = 20
MAX_OCR_PAGES = 60


def ocr_available() -> tuple[bool, str]:
    try:
        import pytesseract
        import pypdfium2  # noqa: F401
        from PIL import Image  # noqa: F401
        pytesseract.get_tesseract_version()
        return True, "ready"
    except ImportError as exc:
        return False, f"Python package missing ({exc.name}). Add it to requirements.txt."
    except Exception:
        return False, "Tesseract program not found. Add a packages.txt file containing 'tesseract-ocr'."


def _ocr_image(img, lang: str = "eng") -> str:
    import pytesseract
    img = img.convert("L")
    return pytesseract.image_to_string(img, lang=lang, config="--psm 3") or ""


def ocr_pdf_page(pdf_doc, index: int, scale: float = 2.5, lang: str = "eng") -> str:
    page = pdf_doc[index]
    try:
        return _ocr_image(page.render(scale=scale).to_pil(), lang)
    finally:
        page.close()


def extract_chunks(files: list[tuple[str, bytes]], chunk_size: int, overlap: int,
                   header_row: int = 0, ocr: bool = True, ocr_lang: str = "eng",
                   progress: Optional[Callable[[str], None]] = None) -> tuple[list[dict], list[str]]:
    chunks: list[dict] = []
    warnings: list[str] = []
    ocr_ok, ocr_msg = ocr_available() if ocr else (False, "OCR disabled")
    for name, data in files:
        lower = name.lower()
        try:
            if lower.endswith(".pdf"):
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(data))
                pdf_doc, ocr_pages, blank_pages = None, 0, 0
                for pno, page in enumerate(reader.pages, start=1):
                    txt = (page.extract_text() or "").strip()
                    used_ocr = False
                    if len(txt) < MIN_TEXT_CHARS:
                        if ocr_ok and ocr_pages < MAX_OCR_PAGES:
                            try:
                                if pdf_doc is None:
                                    import pypdfium2
                                    pdf_doc = pypdfium2.PdfDocument(data)
                                if progress:
                                    progress(f"OCR {name} page {pno}/{len(reader.pages)}")
                                txt = ocr_pdf_page(pdf_doc, pno - 1, lang=ocr_lang).strip()
                                used_ocr, ocr_pages = True, ocr_pages + 1
                            except Exception as exc:
                                warnings.append(f"{name} p.{pno}: OCR failed ({exc}).")
                                txt = ""
                        elif ocr_ok:
                            warnings.append(f"{name}: OCR page limit ({MAX_OCR_PAGES}) reached; "
                                            "remaining scanned pages were skipped.")
                            break
                        elif not txt:
                            blank_pages += 1
                    if not txt:
                        continue
                    loc = f"p.{pno}" + (" (OCR)" if used_ocr else "")
                    for piece in split_text(txt, chunk_size, overlap):
                        chunks.append({"text": piece, "file": name, "loc": loc,
                                       "label": f"{name} {loc}", "ocr": used_ocr})
                if pdf_doc is not None:
                    pdf_doc.close()
                if ocr_pages:
                    warnings.append(f"{name}: {ocr_pages} scanned page(s) were read with OCR. "
                                    "Check critical values (heat numbers, chemistry) against the original.")
                if blank_pages:
                    warnings.append(f"{name}: {blank_pages} page(s) have no text layer and were skipped "
                                    f"(scanned?). OCR status: {ocr_msg}. Enable OCR to read them.")
            elif lower.endswith(IMAGE_EXTS):
                if not ocr_ok:
                    warnings.append(f"{name}: image skipped - {ocr_msg}")
                    continue
                from PIL import Image
                if progress:
                    progress(f"OCR {name}")
                txt = _ocr_image(Image.open(io.BytesIO(data)), ocr_lang).strip()
                if not txt:
                    warnings.append(f"{name}: OCR found no readable text.")
                for piece in split_text(txt, chunk_size, overlap):
                    chunks.append({"text": piece, "file": name, "loc": "image (OCR)",
                                   "label": f"{name} image (OCR)", "ocr": True})
                if txt:
                    warnings.append(f"{name}: read with OCR. Check critical values against the original.")
            elif lower.endswith((".csv", ".xlsx", ".xlsm", ".xls", ".txt")):
                for sheet, df in read_tables(name, data, header_row).items():
                    lines = []
                    for _, r in df.iterrows():
                        parts = [f"{c}: {r[c]}" for c in df.columns if pd.notna(r[c]) and str(r[c]).strip()]
                        lines.append(" | ".join(parts))
                    avg = max(1, int(np.mean([len(x) for x in lines]))) if lines else 1
                    ov_rows = max(0, overlap // avg)
                    i = 0
                    while i < len(lines):
                        j, size = i, 0
                        while j < len(lines) and (size + len(lines[j]) <= chunk_size or j == i):
                            size += len(lines[j]) + 1
                            j += 1
                        loc = f"{sheet} rows {i + 2}-{j + 1}"
                        chunks.append({"text": f"[{sheet}]\n" + "\n".join(lines[i:j]), "file": name,
                                       "loc": loc, "label": f"{name} | {loc}"})
                        if j >= len(lines):
                            break
                        i = max(j - min(ov_rows, j - i - 1), i + 1)
            else:
                warnings.append(f"{name}: unsupported file type, skipped.")
        except DataError as exc:
            warnings.append(str(exc))
        except Exception as exc:
            warnings.append(f"{name}: could not be processed ({exc}).")
    return chunks, warnings


@lru_cache(maxsize=2)
def get_embedder(model_name: str = DEFAULT_EMBED_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], embedder=None, model_name: str = DEFAULT_EMBED_MODEL) -> np.ndarray:
    embedder = embedder or get_embedder(model_name)
    vecs = embedder.encode(texts, batch_size=32, show_progress_bar=False,
                           convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


def default_embed_fn(model_name: str = DEFAULT_EMBED_MODEL, embedder=None) -> Callable[[list[str]], np.ndarray]:
    return lambda texts: embed_texts(texts, embedder=embedder, model_name=model_name)


class VectorIndex:
    """FAISS inner-product index (falls back to NumPy if faiss is unavailable)."""

    def __init__(self, chunks: list[dict], vectors: np.ndarray, embed_fn: Callable):
        self.chunks, self.embed_fn = chunks, embed_fn
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self._faiss = None
        try:
            import faiss
            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors)
        except Exception:
            self._faiss = None

    @property
    def n_files(self) -> int:
        return len({c["file"] for c in self.chunks})

    def search(self, query: str, k: int = 5) -> list[dict]:
        k = max(1, min(k, len(self.chunks)))
        q = np.ascontiguousarray(self.embed_fn([query]), dtype="float32")
        if self._faiss is not None:
            scores, idx = self._faiss.search(q, k)
            pairs = zip(idx[0].tolist(), scores[0].tolist())
        else:
            sims = (self.vectors @ q[0])
            top = np.argsort(-sims)[:k]
            pairs = [(int(i), float(sims[i])) for i in top]
        return [dict(self.chunks[i], score=float(s)) for i, s in pairs if i >= 0]


def build_index(chunks: list[dict], embed_fn: Callable, progress: Optional[Callable[[float], None]] = None,
                batch: int = 64) -> VectorIndex:
    if not chunks:
        raise DataError("No text could be extracted from the uploaded documents.")
    vecs = []
    for i in range(0, len(chunks), batch):
        vecs.append(embed_fn([c["text"] for c in chunks[i:i + batch]]))
        if progress:
            progress(min(1.0, (i + batch) / len(chunks)))
    return VectorIndex(chunks, np.vstack(vecs), embed_fn)


# =============================================================================
# 3. LLM LAYER
# =============================================================================
class LLMError(Exception):
    """Non-retryable model error (bad model name, bad request...)."""


class LLMUnavailable(LLMError):
    """All keys / retries exhausted."""


def _classify(exc: Exception) -> str:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    name, msg = type(exc).__name__.lower(), str(exc).lower()
    if status in (401, 403) or "authentication" in name or "permissiondenied" in name \
            or "invalid api key" in msg or "invalid_api_key" in msg:
        return "auth"
    if status == 429 or "ratelimit" in name or "rate limit" in msg:
        return "retry"
    if isinstance(status, int) and status >= 500:
        return "retry"
    if any(x in name for x in ("connection", "timeout", "internalserver", "unavailable")):
        return "retry"
    return "fatal"


class LLMClient:
    """Groq chat client. Tries each key in order; retries with exponential backoff."""

    def __init__(self, model: str, api_keys: list[tuple[str, str]], temperature: float = 0.2,
                 max_retries: int = 3, backoff: float = 1.5,
                 call_fn: Optional[Callable] = None, sleep: Callable[[float], None] = time.sleep):
        seen, keys = set(), []
        for label, key in api_keys:
            if key and key.strip() and key not in seen:
                seen.add(key)
                keys.append((label, key.strip()))
        self.model, self.keys, self.temperature = model, keys, temperature
        self.max_retries, self.backoff, self._call_fn, self._sleep = max_retries, backoff, call_fn, sleep
        self.events: list[str] = []

    @property
    def configured(self) -> bool:
        return bool(self.keys) or self._call_fn is not None

    def _call(self, key: str, messages: list[dict], max_tokens: int) -> str:
        if self._call_fn is not None:
            return self._call_fn(key, self.model, messages, self.temperature, max_tokens)
        from groq import Groq
        resp = Groq(api_key=key, timeout=60).chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, max_tokens=max_tokens)
        return resp.choices[0].message.content or ""

    def chat(self, messages: list[dict], max_tokens: int = 1500) -> str:
        keys = self.keys or [("test", "")]
        if not self.configured:
            raise LLMUnavailable("No API key configured.")
        last: Optional[Exception] = None
        for label, key in keys:
            for attempt in range(self.max_retries + 1):
                try:
                    text = self._call(key, messages, max_tokens)
                    return text
                except Exception as exc:
                    last = exc
                    kind = _classify(exc)
                    if kind == "auth":
                        self.events.append(f"{label} key rejected; trying next key.")
                        break
                    if kind == "retry":
                        if attempt < self.max_retries:
                            delay = min(20.0, self.backoff * (2 ** attempt)) + random.uniform(0, 0.25)
                            self.events.append(f"{label}: transient error, retry in {delay:.1f}s.")
                            self._sleep(delay)
                            continue
                        self.events.append(f"{label}: retries exhausted; trying next key.")
                        break
                    raise LLMError(f"Model call failed: {exc}") from exc
        raise LLMUnavailable(f"All API keys failed or were rate limited. Last error: {last}")


def extract_json(text: str) -> Any:
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(t[start:end + 1])


RULES = ("Use ONLY the evidence provided. Never invent, estimate or recalculate numbers; copy them exactly. "
         "Cite document sources exactly as given in square brackets, e.g. [file.pdf p.2]. "
         f"If the evidence does not contain the answer, say: \"{NOT_FOUND}\"")


def answer_from_context(llm: LLMClient, question: str, hits: list[dict]) -> str:
    """RAG answer, grounded in the retrieved chunks only."""
    if not hits:
        return NOT_FOUND
    ctx = "\n\n".join(f"[{h['label']}]\n{h['text']}" for h in hits)
    out = llm.chat([
        {"role": "system", "content": "You are a manufacturing document assistant. " + RULES},
        {"role": "user", "content": f"CONTEXT:\n{ctx[:9000]}\n\nQUESTION: {question}\n\nAnswer concisely."},
    ], max_tokens=800)
    if not out.strip():
        raise LLMError("Empty answer from model.")
    return out.strip()


def answer_any_question(
    llm: LLMClient,
    question: str,
    hits: list[dict],
    inventory: Optional[pd.DataFrame] = None,
    bom: Optional[pd.DataFrame] = None,
) -> str:
    """Flexible Q&A over indexed documents + live inventory/BOM summaries.

    Allows the user to ask any type of question (factual lookup, summaries,
    comparisons, calculations, QC status, heat numbers, shortages, etc.)
    while staying strictly grounded in the uploaded data.
    """
    sections = []

    if inventory is not None and not inventory.empty:
        k = inventory_kpis(inventory)
        by_grade = (
            inventory.groupby("grade", as_index=False)[["total_qty", "usable_stock", "qc_hold_qty", "rejected_qty"]]
            .sum()
            .sort_values("usable_stock", ascending=False)
            .head(20)
        )
        sections.append(
            "### LIVE INVENTORY SUMMARY\n"
            + f"Total lines: {int(k['total_lines'])}, Total qty: {fmt_num(k['total_qty'])}, "
            + f"Usable stock: {fmt_num(k['usable_stock'])}, Reserved: {fmt_num(k['reserved'])}, "
            + f"Pending QC: {fmt_num(k['pending_qc'])}, QC hold: {fmt_num(k['qc_hold'])}, "
            + f"Rejected: {fmt_num(k['rejected'])}.\n"
            + df_to_md(by_grade, 20)
        )

    if inventory is not None and bom is not None and not bom.empty:
        res = analyze_bom(inventory, bom)
        cnt = res["Status"].value_counts()
        short = res[res["Status"] != "Available"]
        sections.append(
            "### LIVE BOM ANALYSIS SUMMARY\n"
            + f"BOM lines: {len(res)}, Available: {int(cnt.get('Available', 0))}, "
            + f"Partial: {int(cnt.get('Partial', 0))}, Shortage: {int(cnt.get('Shortage', 0))}.\n"
            + (df_to_md(short, 15) if not short.empty else "No shortages.")
        )

    if hits:
        doc_ctx = "\n\n".join(f"[{h['label']}]\n{h['text']}" for h in hits)
        sections.append("### RETRIEVED DOCUMENT EXCERPTS\n" + doc_ctx[:9000])

    if not sections:
        return "No documents, inventory, or BOM are currently uploaded. Please upload files first."

    combined_ctx = "\n\n".join(sections)
    system = (
        "You are MatriAI, a helpful and precise manufacturing assistant. "
        "Answer ANY type of question the user asks about their uploaded documents, inventory, or BOM — "
        "including summaries, comparisons, lists, heat/batch lookups, chemical/mechanical properties, "
        "QC blockers, and shortages. "
        "Be strictly faithful to the provided context; copy numbers accurately and cite document sources "
        "in square brackets like [file.pdf p.2]. If something is truly absent from the context, state clearly "
        "what is missing."
    )
    out = llm.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": f"CONTEXT:\n{combined_ctx[:12000]}\n\nUSER QUESTION: {question}"},
        ],
        max_tokens=900,
    )
    if not out.strip():
        raise LLMError("Empty answer from model.")
    return out.strip()


# =============================================================================
# 4. WORKFLOW  (Planning -> Content generation -> Refinement)
# =============================================================================
SECTIONS = ["Executive summary", "Material availability", "QC blockers",
            "Shortages & actions", "Document findings"]
ANALYSES = {
    "inventory_overview": ("Material availability", "Inventory totals and usable stock by grade"),
    "stock_by_location": ("Material availability", "Usable stock by storage location"),
    "bom_availability": ("Material availability", "BOM lines vs usable stock (Available/Partial/Shortage)"),
    "qc_blockers": ("QC blockers", "Material pending QC, on QC hold or rejected"),
    "shortages": ("Shortages & actions", "BOM lines with shortage and suggested issue sources"),
}
TASK_TYPES = ("data_analysis", "document_retrieval")
DEFAULT_GOAL = ("Produce a Production Readiness Report for the uploaded BOM: material availability, "
                "QC blockers, shortages with actions, and relevant findings from the documents.")


@dataclass
class WorkflowInputs:
    inventory: Optional[pd.DataFrame] = None
    bom: Optional[pd.DataFrame] = None
    index: Optional[VectorIndex] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class WorkflowContext:
    goal: str
    data_summary: str = ""
    inputs: Optional[WorkflowInputs] = None
    plan: list[dict] = field(default_factory=list)
    plan_source: str = ""
    evidence: dict[str, dict] = field(default_factory=dict)
    draft: dict[str, str] = field(default_factory=dict)
    review_issues: list[list[dict]] = field(default_factory=list)
    final_sections: dict[str, str] = field(default_factory=dict)
    final_report: str = ""
    changes: list[str] = field(default_factory=list)
    stage_status: dict[str, str] = field(default_factory=lambda: {
        "planning": "pending", "generation": "pending", "refinement": "pending"})
    logs: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    llm_failures: int = 0
    llm_dead: bool = False
    bom_result: Optional[pd.DataFrame] = None

    def log(self, msg: str) -> None:
        self.logs.append(f"{time.strftime('%H:%M:%S')}  {msg}")


Progress = Optional[Callable[[dict], None]]


def _emit(cb: Progress, ctx: WorkflowContext, stage: str, state: str, msg: str, frac: float) -> None:
    ctx.stage_status[stage] = state
    ctx.log(f"[{stage}] {msg}")
    if cb:
        try:
            cb({"stage": stage, "state": state, "message": msg, "progress": frac})
        except Exception:
            pass


def summarize_inputs(inp: WorkflowInputs) -> str:
    parts = []
    if inp.inventory is not None:
        k = inventory_kpis(inp.inventory)
        parts.append(f"Inventory: loaded ({int(k['total_lines'])} lines, usable stock {fmt_num(k['usable_stock'])}).")
    else:
        parts.append("Inventory: NOT loaded.")
    parts.append(f"BOM / work order: loaded ({len(inp.bom)} lines)." if inp.bom is not None
                 else "BOM / work order: NOT loaded.")
    parts.append(f"Documents: indexed ({len(inp.index.chunks)} chunks from {inp.index.n_files} file(s))."
                 if inp.index is not None else "Documents: NOT indexed.")
    return " ".join(parts)


def _llm_call(ctx: WorkflowContext, llm: Optional[LLMClient], messages: list[dict], max_tokens: int = 1200) -> str:
    if llm is None or ctx.llm_dead or not llm.configured:
        raise LLMUnavailable("LLM not available for this run.")
    try:
        out = llm.chat(messages, max_tokens=max_tokens)
        ctx.llm_failures = 0
        for ev in llm.events:
            ctx.log(f"[llm] {ev}")
        llm.events.clear()
        return out
    except LLMError as exc:
        ctx.llm_failures += 1
        for ev in llm.events:
            ctx.log(f"[llm] {ev}")
        llm.events.clear()
        if isinstance(exc, LLMUnavailable) or ctx.llm_failures >= 3:
            ctx.llm_dead = True
            ctx.log("[llm] marked unavailable; remaining steps use deterministic fallbacks.")
        raise


def validate_plan(obj: Any) -> tuple[list[dict], list[str]]:
    errs: list[str] = []
    if not isinstance(obj, dict) or not isinstance(obj.get("tasks"), list) or not obj["tasks"]:
        return [], ["Top level must be {\"tasks\": [ ... ]} with at least one task."]
    tasks, ids = [], set()
    for n, t in enumerate(obj["tasks"][:10], start=1):
        if not isinstance(t, dict):
            errs.append(f"Task {n} is not an object.")
            continue
        tid, ttype, title = t.get("id"), t.get("type"), t.get("title")
        if not isinstance(tid, str) or not tid.strip() or tid in ids:
            errs.append(f"Task {n}: 'id' must be a unique non-empty string.")
            continue
        if ttype not in TASK_TYPES:
            errs.append(f"Task {tid}: 'type' must be one of {TASK_TYPES}.")
            continue
        if not isinstance(title, str) or not title.strip():
            errs.append(f"Task {tid}: 'title' is required.")
            continue
        clean = {"id": tid, "type": ttype, "title": title.strip()}
        if ttype == "data_analysis":
            if t.get("analysis") not in ANALYSES:
                errs.append(f"Task {tid}: 'analysis' must be one of {list(ANALYSES)}.")
                continue
            clean["analysis"] = t["analysis"]
        else:
            qs = t.get("questions")
            if not isinstance(qs, list) or not qs or not all(isinstance(q, str) and q.strip() for q in qs):
                errs.append(f"Task {tid}: 'questions' must be a non-empty list of strings.")
                continue
            clean["questions"] = [q.strip() for q in qs[:4]]
        ids.add(tid)
        tasks.append(clean)
    if errs or not tasks:
        return [], errs or ["No valid tasks."]
    return tasks, []


def default_plan(inp: WorkflowInputs) -> list[dict]:
    tasks: list[dict] = []

    def add(**kw):
        tasks.append({"id": f"t{len(tasks) + 1}", **kw})

    if inp.inventory is not None:
        add(type="data_analysis", title="Inventory totals and usable stock", analysis="inventory_overview")
        add(type="data_analysis", title="Usable stock by location", analysis="stock_by_location")
        add(type="data_analysis", title="QC-blocked material", analysis="qc_blockers")
    if inp.inventory is not None and inp.bom is not None:
        add(type="data_analysis", title="BOM availability check", analysis="bom_availability")
        add(type="data_analysis", title="Shortages and issue sources", analysis="shortages")
    if inp.index is not None:
        add(type="document_retrieval", title="MTC chemical and mechanical properties", questions=[
            "What chemical composition and mechanical properties (yield, tensile, elongation) are reported per heat number?"])
        add(type="document_retrieval", title="Non-conformances and inspection findings", questions=[
            "Are any non-conformances, deviations, failed tests or hold points mentioned in the inspection records?"])
        add(type="document_retrieval", title="Applicable standards", questions=[
            "Which material standards or specifications do the certificates and procedures reference?"])
    return tasks


def stage_planning(ctx: WorkflowContext, llm: Optional[LLMClient]) -> None:
    inp = ctx.inputs
    system = ("You are a planning agent for a manufacturing readiness workflow. Reply with JSON only, no prose. "
              "Schema: {\"tasks\":[{\"id\":\"t1\",\"type\":\"data_analysis\",\"title\":\"...\",\"analysis\":\"<name>\"},"
              "{\"id\":\"t2\",\"type\":\"document_retrieval\",\"title\":\"...\",\"questions\":[\"...\"]}]}. "
              "Allowed 'analysis' names: " + ", ".join(f"{k} ({v[1]})" for k, v in ANALYSES.items()) + ". "
              "Plan at most 8 tasks. Only plan tasks the available data can support.")
    user = f"GOAL: {ctx.goal}\n\nAVAILABLE DATA: {ctx.data_summary}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in (1, 2):
        raw = ""
        try:
            raw = _llm_call(ctx, llm, messages, max_tokens=900)
            tasks, errs = validate_plan(extract_json(raw))
        except LLMError as exc:
            ctx.log(f"Planner LLM unavailable: {exc}")
            break
        except (ValueError, json.JSONDecodeError) as exc:
            tasks, errs = [], [f"Output was not valid JSON ({exc})."]
        if tasks:
            ctx.plan, ctx.plan_source = tasks, "llm" + (" (after correction)" if attempt == 2 else "")
            return
        ctx.log(f"Plan invalid (attempt {attempt}): {'; '.join(errs)}")
        if attempt == 1:
            messages = messages + [
                {"role": "assistant", "content": (raw or "")[:1500]},
                {"role": "user", "content": "Your JSON was invalid: " + "; ".join(errs)
                 + " Return corrected JSON only."}]
    ctx.plan, ctx.plan_source = default_plan(inp), "rule-based fallback"
    ctx.errors.append("Planner output unavailable or invalid; the default rule-based plan was used.")


def _ensure_bom_result(ctx: WorkflowContext) -> pd.DataFrame:
    inp = ctx.inputs
    if inp.inventory is None:
        raise DataError("Inventory not loaded.")
    if inp.bom is None:
        raise DataError("BOM / work order not loaded.")
    if ctx.bom_result is None:
        ctx.bom_result = analyze_bom(inp.inventory, inp.bom)
    return ctx.bom_result


def run_data_task(ctx: WorkflowContext, analysis: str) -> dict:
    inp = ctx.inputs
    if analysis in ("inventory_overview", "stock_by_location", "qc_blockers") and inp.inventory is None:
        raise DataError("Inventory not loaded.")
    if analysis == "inventory_overview":
        inv = inp.inventory
        facts = inventory_kpis(inv)
        tbl = (inv.groupby("grade", as_index=False)[["total_qty", "usable_stock", "qc_hold_qty", "rejected_qty"]]
               .sum().sort_values("usable_stock", ascending=False))
        tbl.columns = ["Grade", "Total", "Usable", "QC Hold", "Rejected"]
        return {"facts": facts, "table": tbl}
    if analysis == "stock_by_location":
        inv = inp.inventory
        tbl = (inv.assign(location=inv["location"].replace("", "(unspecified)"))
               .groupby("location", as_index=False)["usable_stock"].sum().sort_values("usable_stock", ascending=False))
        tbl.columns = ["Location", "Usable"]
        return {"facts": {"locations": float(len(tbl))}, "table": tbl}
    if analysis == "qc_blockers":
        inv = inp.inventory
        b = inv[(inv["pending_qc_qty"] > 0) | (inv["qc_hold_qty"] > 0) | (inv["rejected_qty"] > 0)]
        tbl = b[["heat_no", "grade", "thickness", "location", "pending_qc_qty", "qc_hold_qty", "rejected_qty"]].copy()
        tbl.columns = ["Heat/Batch", "Grade", "Thickness", "Location", "Pending QC", "QC Hold", "Rejected"]
        facts = {"blocked_lines": float(len(b)), "pending_qc": float(b["pending_qc_qty"].sum()),
                 "qc_hold": float(b["qc_hold_qty"].sum()), "rejected": float(b["rejected_qty"].sum())}
        return {"facts": facts, "table": tbl}
    res = _ensure_bom_result(ctx)
    if analysis == "bom_availability":
        counts = res["Status"].value_counts()
        facts = {"bom_lines": float(len(res)), "available_lines": float(counts.get("Available", 0)),
                 "partial_lines": float(counts.get("Partial", 0)), "shortage_lines": float(counts.get("Shortage", 0))}
        return {"facts": facts, "table": res[["Line", "Grade", "Thickness", "Dimensions", "Required",
                                              "Allocated", "Shortage", "Status"]]}
    if analysis == "shortages":
        short = res[res["Status"] != "Available"]
        facts = {"short_lines": float(len(short)), "total_shortage_qty": float(short["Shortage"].sum())}
        return {"facts": facts, "table": short[["Line", "Grade", "Thickness", "Dimensions", "Required",
                                                "Shortage", "Status", "Issue From", "Blocked in QC"]]}
    raise DataError(f"Unknown analysis '{analysis}'.")


def run_retrieval_task(ctx: WorkflowContext, llm: Optional[LLMClient], task: dict, k: int) -> dict:
    index = ctx.inputs.index
    if index is None:
        raise DataError("No document index available.")
    answers, sources, llm_used_fallback = [], [], False
    for q in task["questions"]:
        hits = index.search(q, k)
        labels = list(dict.fromkeys(h["label"] for h in hits))
        try:
            if llm is None or ctx.llm_dead or not llm.configured:
                raise LLMUnavailable("LLM not available for this run.")
            try:
                ans = answer_from_context(llm, q, hits)
                ctx.llm_failures = 0
            except LLMUnavailable:
                ctx.llm_dead = True
                raise
        except LLMError as exc:
            llm_used_fallback = True
            ctx.log(f"LLM unavailable for '{q[:40]}...': {exc}")
            ans = "(Model unavailable - raw excerpts) " + " ".join(
                f"[{h['label']}] {h['text'][:250].strip()}" for h in hits[:2])
        answers.append({"question": q, "answer": ans, "sources": labels})
        sources.extend(labels)
    return {"answers": answers, "sources": list(dict.fromkeys(sources)),
            "status": "partial" if llm_used_fallback else "ok"}


SECTION_FOR_DOC = "Document findings"


def _task_section(ev: dict) -> str:
    return SECTION_FOR_DOC if ev.get("type") == "document_retrieval" else ANALYSES.get(ev.get("analysis"), (SECTIONS[1],))[0]


def evidence_text(ctx: WorkflowContext, section: str, max_chars: int = 7000) -> str:
    parts = []
    for ev in ctx.evidence.values():
        if section != "Executive summary" and _task_section(ev) != section:
            continue
        head = f"### {ev['title']} (status: {ev['status']})"
        if ev["status"] in ("failed", "skipped"):
            parts.append(f"{head}\nNo result: {ev.get('error', '')}")
            continue
        body = []
        if ev.get("facts"):
            body.append("Facts: " + "; ".join(f"{k.replace('_', ' ')} = {fmt_num(v)}" for k, v in ev["facts"].items()))
        if ev.get("table") is not None and section != "Executive summary":
            body.append(df_to_md(ev["table"], 15))
        for a in ev.get("answers", []):
            lim = 300 if section == "Executive summary" else 1200
            body.append(f"Q: {a['question']}\nA: {a['answer'][:lim]}")
        parts.append(head + "\n" + "\n".join(body))
    return ("\n\n".join(parts) or "No evidence collected for this section.")[:max_chars]


def known_labels(ctx: WorkflowContext) -> set[str]:
    return {s for ev in ctx.evidence.values() for s in ev.get("sources", [])}


def template_narrative(ctx: WorkflowContext, section: str) -> str:
    evs = [e for e in ctx.evidence.values() if section == "Executive summary" or _task_section(e) == section]
    ok = [e for e in evs if e["status"] in ("ok", "partial")]
    if section == "Executive summary":
        lines = [f"- Analysis tasks completed: {len(ok)} of {len(evs)}."]
        for e in ok:
            f = e.get("facts", {})
            if "usable_stock" in f:
                lines.append(f"- Usable stock: {fmt_num(f['usable_stock'])} of {fmt_num(f['total_qty'])} total.")
            if "total_shortage_qty" in f:
                lines.append(f"- Shortage: {fmt_num(f['total_shortage_qty'])} units across {fmt_num(f['short_lines'])} BOM line(s).")
            if "shortage_lines" in f:
                lines.append(f"- BOM lines: {fmt_num(f['available_lines'])} available, {fmt_num(f['partial_lines'])} partial, "
                             f"{fmt_num(f['shortage_lines'])} shortage.")
            if "qc_hold" in f and "blocked_lines" in f:
                lines.append(f"- QC-blocked: pending {fmt_num(f['pending_qc'])}, hold {fmt_num(f['qc_hold'])}, "
                             f"rejected {fmt_num(f['rejected'])}.")
        failed = [e["title"] for e in evs if e["status"] in ("failed", "skipped")]
        if failed:
            lines.append("- Not assessed: " + ", ".join(failed) + ".")
        return "\n".join(lines)
    if not ok:
        return "Not assessed in this run - no completed analysis is available for this section."
    lines = []
    for e in ok:
        if e.get("facts"):
            lines.append(f"- {e['title']}: " + ", ".join(
                f"{k.replace('_', ' ')} {fmt_num(v)}" for k, v in e["facts"].items()) + ".")
        for a in e.get("answers", []):
            src = " ".join(f"[{s}]" for s in a["sources"][:3])
            lines.append(f"- {a['question']} -> {a['answer'][:400]} {src}".strip())
    return "\n".join(lines)


def stage_generation(ctx: WorkflowContext, llm: Optional[LLMClient], k: int, cb: Progress) -> None:
    n = max(1, len(ctx.plan))
    for i, task in enumerate(ctx.plan, start=1):
        _emit(cb, ctx, "generation", "running", f"Task {i}/{n}: {task['title']}", 0.25 + 0.30 * (i - 1) / n)
        ev = {"task_id": task["id"], "title": task["title"], "type": task["type"],
              "analysis": task.get("analysis"), "status": "ok", "sources": []}
        try:
            if task["type"] == "data_analysis":
                ev.update(run_data_task(ctx, task["analysis"]))
            else:
                ev.update(run_retrieval_task(ctx, llm, task, k))
        except DataError as exc:
            ev.update(status="skipped", error=str(exc))
            ctx.errors.append(f"Task '{task['title']}' skipped: {exc}")
        except Exception as exc:
            ev.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            ctx.errors.append(f"Task '{task['title']}' failed: {exc}")
        ctx.evidence[task["id"]] = ev
        ctx.log(f"Task {task['id']} -> {ev['status']}")
    for j, sec in enumerate(SECTIONS):
        _emit(cb, ctx, "generation", "running", f"Drafting section: {sec}", 0.55 + 0.15 * j / len(SECTIONS))
        narrative = None
        has_evidence = any(e["status"] in ("ok", "partial") for e in ctx.evidence.values()
                           if sec == "Executive summary" or _task_section(e) == sec)
        if has_evidence:
            try:
                prompt = (f"Write the '{sec}' section of a Production Readiness Report for Stores, QC, Production and "
                          f"Planning.\nGOAL: {ctx.goal}\n\nEVIDENCE:\n{evidence_text(ctx, sec)}\n\n"
                          "Write 3-7 concise markdown bullets or a short paragraph. Do NOT include tables (they are added "
                          "automatically). Mention any task that has no result as a gap.")
                out = _llm_call(ctx, llm, [{"role": "system", "content": "You write factual manufacturing reports. " + RULES},
                                           {"role": "user", "content": prompt}], 900).strip()
                if len(out) >= 20:
                    narrative = out
                else:
                    ctx.log(f"Section '{sec}': model output too short; using template.")
            except LLMError as exc:
                ctx.log(f"Section '{sec}': LLM unavailable ({exc}); using template.")
        ctx.draft[sec] = narrative or template_narrative(ctx, sec)


def assemble_report(ctx: WorkflowContext, sections: dict[str, str], with_gaps: bool = True) -> str:
    out = ["# Production Readiness Report", f"_Goal: {ctx.goal}_", f"_Data: {ctx.data_summary}_", ""]
    for n, sec in enumerate(SECTIONS, start=1):
        out += [f"## {n}. {sec}", sections.get(sec, "").strip() or "_No content._", ""]
        if sec != "Executive summary":
            for ev in ctx.evidence.values():
                if _task_section(ev) == sec and ev["status"] in ("ok", "partial") and ev.get("table") is not None \
                        and not ev["table"].empty:
                    out += [f"**{ev['title']}**", df_to_md(ev["table"], 25), ""]
        if sec == SECTION_FOR_DOC:
            srcs = sorted(known_labels(ctx))
            if srcs:
                out += ["**Sources consulted:** " + "; ".join(f"[{s}]" for s in srcs), ""]
    if with_gaps:
        gaps = [f"- {e}" for e in ctx.errors]
        for e in ctx.evidence.values():
            if e["status"] in ("failed", "skipped"):
                gaps.append(f"- GAP: '{e['title']}' - {e.get('error', 'no result')}")
        if ctx.inputs and ctx.inputs.warnings:
            gaps += [f"- Data warning: {w}" for w in ctx.inputs.warnings]
        if ctx.llm_dead:
            gaps.append("- The language model was unavailable for part of this run; deterministic text was used there.")
        left = [i for i in (ctx.review_issues[-1] if ctx.review_issues else []) if i.get("unresolved")]
        gaps += [f"- Unresolved review issue ({i['section']}): {i['problem']}" for i in left]
        out += ["## Data gaps & warnings", "\n".join(dict.fromkeys(gaps)) or "None - all planned tasks completed.", ""]
    return "\n".join(out)


_NUM = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")


def _numbers(text: str) -> set[str]:
    return {fmt_num(float(m.replace(",", ""))) for m in _NUM.findall(re.sub(r"\[[^\[\]]*\]", " ", text))}


def deterministic_review(ctx: WorkflowContext, sections: dict[str, str]) -> list[dict]:
    issues = []
    labels = known_labels(ctx)
    all_ev_nums = _numbers(evidence_text(ctx, "Executive summary", 10 ** 6))
    for sec in SECTIONS:
        text = sections.get(sec, "")
        if len(text.strip()) < 15:
            issues.append({"section": sec, "problem": "Section is missing or empty."})
            continue
        allowed = _numbers(evidence_text(ctx, sec, 10 ** 6)) | (all_ev_nums if sec == "Executive summary" else set())
        bad = sorted(n for n in _numbers(text) - allowed if len(n.replace(".", "")) > 1)
        if bad:
            issues.append({"section": sec, "problem": "Numbers not found in the evidence: " + ", ".join(bad[:6])})
        for c in re.findall(r"\[([^\[\]]{3,160})\]", text):
            if re.search(r"[A-Za-z]", c) and c not in labels:
                issues.append({"section": sec, "problem": f"Citation [{c}] does not match any retrieved source."})
                break
    doc_ok = any(e.get("sources") for e in ctx.evidence.values() if e["status"] in ("ok", "partial"))
    if doc_ok and not re.search(r"\[[^\[\]]+\]", sections.get(SECTION_FOR_DOC, "")):
        issues.append({"section": SECTION_FOR_DOC, "problem": "Document findings contain no source citations."})
    for e in ctx.evidence.values():
        f = e.get("facts", {})
        if f.get("total_shortage_qty", 0) > 0 and re.search(r"\bno shortages?\b", sections.get("Shortages & actions", ""), re.I):
            issues.append({"section": "Shortages & actions",
                           "problem": "Text says there is no shortage but the computed shortage is "
                                      f"{fmt_num(f['total_shortage_qty'])}."})
    return issues


def validate_review(obj: Any) -> list[dict]:
    if not isinstance(obj, dict) or not isinstance(obj.get("issues"), list):
        raise ValueError("expected {\"issues\": [...]}")
    out = []
    for i in obj["issues"][:10]:
        if isinstance(i, dict) and isinstance(i.get("problem"), str) and i["problem"].strip():
            sec = i.get("section") if i.get("section") in SECTIONS else "General"
            out.append({"section": sec, "problem": i["problem"].strip()[:300]})
    return out


def llm_review(ctx: WorkflowContext, llm: Optional[LLMClient], sections: dict[str, str]) -> list[dict]:
    report = assemble_report(ctx, sections, with_gaps=False)
    prompt = ("Review this DRAFT report against the EVIDENCE. Check: (1) every quantity matches the evidence, "
              "(2) document claims have citations, (3) no claim lacks evidence, (4) no section is missing.\n"
              "Reply JSON only: {\"issues\":[{\"section\":\"<exact section name or General>\",\"problem\":\"...\"}]}. "
              "Return {\"issues\":[]} if there are none.\n\nEVIDENCE:\n" + evidence_text(ctx, "Executive summary", 6000)
              + "\n\nDRAFT:\n" + report[:7000])
    raw = _llm_call(ctx, llm, [{"role": "system", "content": "You are a strict report reviewer. " + RULES},
                               {"role": "user", "content": prompt}], 800)
    return validate_review(extract_json(raw))


def stage_refinement(ctx: WorkflowContext, llm: Optional[LLMClient], max_loops: int, cb: Progress) -> None:
    sections = dict(ctx.draft)
    for loop in range(1, max_loops + 1):
        _emit(cb, ctx, "refinement", "running", f"Review pass {loop}/{max_loops}", 0.72 + 0.12 * (loop - 1))
        issues = deterministic_review(ctx, sections)
        try:
            for i in llm_review(ctx, llm, sections):
                if i not in issues:
                    issues.append(i)
        except LLMError as exc:
            ctx.log(f"LLM reviewer skipped: {exc}")
        except (ValueError, json.JSONDecodeError) as exc:
            ctx.log(f"LLM reviewer returned invalid output ({exc}); relying on deterministic checks.")
        ctx.review_issues.append(issues)
        if not issues:
            ctx.log("Review found no issues.")
            break
        targets = SECTIONS if any(i["section"] == "General" for i in issues) else sorted(
            {i["section"] for i in issues}, key=SECTIONS.index)
        for sec in targets:
            sec_issues = [i["problem"] for i in issues if i["section"] in (sec, "General")]
            new = None
            try:
                prompt = (f"Rewrite the '{sec}' section to fix these issues:\n- " + "\n- ".join(sec_issues)
                          + f"\n\nCURRENT TEXT:\n{sections[sec]}\n\nEVIDENCE:\n{evidence_text(ctx, sec)}\n\n"
                          "Return only the corrected section text (no heading, no tables).")
                cand = _llm_call(ctx, llm, [{"role": "system", "content": "You are a careful report editor. " + RULES},
                                            {"role": "user", "content": prompt}], 900).strip()
                if len(cand) >= 20:
                    trial = dict(sections, **{sec: cand})
                    if not [x for x in deterministic_review(ctx, trial) if x["section"] == sec]:
                        new, how = cand, "rewritten by the model"
            except LLMError as exc:
                ctx.log(f"Rewrite of '{sec}' by LLM failed: {exc}")
            if new is None and [x for x in deterministic_review(ctx, sections) if x["section"] == sec]:
                new, how = template_narrative(ctx, sec), "replaced with the deterministic template"
            if new is not None:
                sections[sec] = new
                ctx.changes.append(f"Loop {loop} - {sec}: {how}. Issue(s): {'; '.join(sec_issues)[:200]}")
    final_issues = deterministic_review(ctx, sections)
    for i in final_issues:
        i["unresolved"] = True
    if final_issues:
        ctx.review_issues.append(final_issues)
    ctx.final_sections = sections
    ctx.final_report = assemble_report(ctx, sections)
    if not ctx.changes:
        ctx.changes.append("No changes were needed after review.")


def run_workflow(goal: str, inputs: WorkflowInputs, llm: Optional[LLMClient], retrieval_k: int = 5,
                 max_refine: int = 2, progress: Progress = None) -> WorkflowContext:
    ctx = WorkflowContext(goal=(goal or "").strip() or DEFAULT_GOAL, inputs=inputs)
    ctx.data_summary = summarize_inputs(inputs)
    if inputs.inventory is None and inputs.bom is None and inputs.index is None:
        ctx.errors.append("No data loaded. Upload an inventory file, a BOM and/or documents first.")
        for s in ctx.stage_status:
            ctx.stage_status[s] = "skipped"
        ctx.final_report = ("# Production Readiness Report\n\nNothing to analyse: upload inventory, BOM and/or "
                            "documents, then run the workflow again.")
        _emit(progress, ctx, "planning", "failed", "No input data.", 1.0)
        return ctx
    stages = [("planning", lambda: stage_planning(ctx, llm), 0.05, 0.2),
              ("generation", lambda: stage_generation(ctx, llm, retrieval_k, progress), 0.25, 0.7),
              ("refinement", lambda: stage_refinement(ctx, llm, max_refine, progress), 0.72, 1.0)]
    for name, fn, start, end in stages:
        t0 = time.perf_counter()
        _emit(progress, ctx, name, "running", f"{name.capitalize()} started", start)
        try:
            fn()
            state = "done"
        except Exception as exc:
            state = "failed"
            ctx.errors.append(f"Stage '{name}' failed: {type(exc).__name__}: {exc}")
            if name == "planning":
                ctx.plan, ctx.plan_source = default_plan(inputs), "rule-based fallback"
            elif name == "generation":
                for sec in SECTIONS:
                    ctx.draft.setdefault(sec, template_narrative(ctx, sec))
            elif name == "refinement":
                ctx.final_sections = dict(ctx.draft)
                ctx.final_report = assemble_report(ctx, ctx.final_sections)
        ctx.timings[name] = round(time.perf_counter() - t0, 2)
        _emit(progress, ctx, name, state, f"{name.capitalize()} {state} in {ctx.timings[name]}s", end)
    if not ctx.final_report:
        ctx.final_report = assemble_report(ctx, ctx.final_sections or ctx.draft)
    return ctx


# =============================================================================
# 5. EXPORT HELPERS
# =============================================================================
def report_to_excel(ctx: WorkflowContext) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Production Readiness Report": ctx.final_report.splitlines()}).to_excel(
            xw, "Report", index=False)
        pd.DataFrame(ctx.plan).astype(str).to_excel(xw, "Plan", index=False)
        for ev in ctx.evidence.values():
            if ev.get("table") is not None and not ev["table"].empty:
                ev["table"].to_excel(xw, f"{ev['task_id']}_{ev['title']}"[:31].replace("/", "-"), index=False)
        pd.DataFrame({"Changes made": ctx.changes}).to_excel(xw, "Changes", index=False)
        pd.DataFrame({"Log": ctx.logs}).to_excel(xw, "Log", index=False)
    return buf.getvalue()
