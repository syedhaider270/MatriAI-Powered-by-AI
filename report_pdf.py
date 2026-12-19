"""
report_pdf.py - Production Readiness Report PDF builder for MatriAI.

Produces an A4 report laid out with common document-control practice
(ISO 9001-style): cover page, document control table, review/approval block,
numbered pages, revision and document number on every page, and appendices
stating the basis of preparation and limitations.

This is NOT a certified standards-compliant document; it follows common
conventions so it can be reviewed and signed within a quality system.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ----------------------------------------------------------------- palette
NAVY = colors.HexColor("#0f2a5f")
BLUE = colors.HexColor("#1d4ed8")
LIGHT = colors.HexColor("#eef2ff")
LINE = colors.HexColor("#cbd5e1")
GREY = colors.HexColor("#64748b")
INK = colors.HexColor("#1e293b")
ZEBRA = colors.HexColor("#f8fafc")
STATUS_BG = {
    "available": colors.HexColor("#dcfce7"),
    "partial": colors.HexColor("#fef3c7"),
    "partly blocked": colors.HexColor("#fef3c7"),
    "shortage": colors.HexColor("#fee2e2"),
    "unusable": colors.HexColor("#fee2e2"),
}

PAGE_W, PAGE_H = A4
MARGIN_X = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN_X

# ------------------------------------------------------------------ styles
_base = getSampleStyleSheet()


def _style(name: str, **kw) -> ParagraphStyle:
    kw.setdefault("parent", _base["Normal"])
    return ParagraphStyle(name, **kw)


S_BODY = _style("MBody", fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=4, alignment=TA_LEFT)
S_H2 = _style("MH2", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY, spaceBefore=12, spaceAfter=5)
S_H3 = _style("MH3", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=BLUE, spaceBefore=8, spaceAfter=3)
S_BUL = _style("MBul", parent=S_BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)
S_QUOTE = _style("MQuote", parent=S_BODY, leftIndent=10, textColor=GREY, fontName="Helvetica-Oblique")
S_CELL = _style("MCell", fontName="Helvetica", fontSize=8.3, leading=10.5, textColor=INK)
S_CELLB = _style("MCellB", parent=S_CELL, fontName="Helvetica-Bold", textColor=colors.white)
S_KEY = _style("MKey", parent=S_CELL, fontName="Helvetica-Bold", textColor=NAVY)
S_TITLE = _style("MTitle", fontName="Helvetica-Bold", fontSize=26, leading=31, textColor=NAVY, spaceAfter=6)
S_SUB = _style("MSub", fontName="Helvetica", fontSize=12, leading=16, textColor=GREY, spaceAfter=14)
S_BRAND = _style("MBrand", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=BLUE, spaceAfter=30)
S_NOTE = _style("MNote", fontName="Helvetica-Oblique", fontSize=8, leading=10.5, textColor=GREY)

# ---------------------------------------------------------------- helpers
_CHAR_MAP = {
    "\u2192": "->", "\u2190": "<-", "\u2265": ">=", "\u2264": "<=", "\u2212": "-",
    "\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"',
    "\u201d": '"', "\u2022": "-", "\u00a0": " ", "\u2026": "...", "\u00d7": "x",
    "\u2713": "OK", "\u2714": "OK", "\u26a0": "!", "\u2248": "~", "\u00b7": "-",
}


def _clean(text: Any) -> str:
    """Make text safe for the built-in Helvetica font (cp1252)."""
    s = "" if text is None else str(text)
    for k, v in _CHAR_MAP.items():
        s = s.replace(k, v)
    return s.encode("cp1252", "ignore").decode("cp1252")


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _inline(text: str) -> str:
    """Markdown inline (**bold**, *italic*, `code`) -> reportlab markup."""
    s = _esc(_clean(text))
    s = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return s


def _fmt(v: Any, digits: int = 2) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return _clean(v)
    if f == int(f) and abs(f) < 1e12:
        return f"{int(f):,}"
    return f"{f:,.{digits}f}"


def _pct(part: float, whole: float) -> str:
    return f"{(part / whole * 100):.1f}%" if whole else "n/a"


def _status_color(text: str):
    return STATUS_BG.get(str(text).strip().lower())


def _col_widths(rows: list[list[str]], total: float) -> list[float]:
    """Heuristic widths from content length, with min/max shares."""
    n = len(rows[0])
    lens = [0.0] * n
    for r in rows:
        for i in range(n):
            cell = r[i] if i < len(r) else ""
            lens[i] = max(lens[i], min(len(cell), 40))
    lens = [max(l, 6) for l in lens]
    s = sum(lens)
    w = [max(total * 0.08, total * l / s) for l in lens]
    k = total / sum(w)
    return [x * k for x in w]


def _make_table(rows: list[list[str]], numeric_cols: set[int] | None = None, widths: list[float] | None = None) -> Table:
    numeric_cols = numeric_cols or set()
    n = len(rows[0])
    data: list[list[Paragraph]] = []
    for ri, r in enumerate(rows):
        r = list(r) + [""] * (n - len(r))
        row = []
        for ci, c in enumerate(r[:n]):
            if ri == 0:
                row.append(Paragraph(_inline(c), S_CELLB))
            else:
                st = ParagraphStyle("c", parent=S_CELL, alignment=2 if ci in numeric_cols else 0)
                row.append(Paragraph(_inline(c), st))
        data.append(row)
    t = Table(data, colWidths=widths or _col_widths(rows, CONTENT_W), repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for ri in range(1, len(rows)):
        if ri % 2 == 0:
            style.append(("BACKGROUND", (0, ri), (-1, ri), ZEBRA))
        for ci, c in enumerate(rows[ri][:n]):
            col = _status_color(c) if len(str(c)) < 16 else None
            if col is not None:
                style.append(("BACKGROUND", (ci, ri), (ci, ri), col))
    t.setStyle(TableStyle(style))
    return t


def _kv_table(pairs: list[tuple[str, str]], key_w: float = 48 * mm) -> Table:
    data = [[Paragraph(_inline(k), S_KEY), Paragraph(_inline(v), S_CELL)] for k, v in pairs]
    t = Table(data, colWidths=[key_w, CONTENT_W - key_w])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


# --------------------------------------------------- markdown -> flowables
_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _is_numeric_like(s: str) -> bool:
    return bool(re.fullmatch(r"[-+]?[\d,]*\.?\d+\s*%?", s.strip()))


def markdown_to_flowables(md: str, skip_title: str = "") -> list:
    out: list = []
    lines = _clean(md).replace("\r\n", "\n").split("\n")
    i, n = 0, len(lines)
    first_heading = True
    in_code = False
    while i < n:
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code = not in_code
            i += 1
            continue
        if in_code or not stripped:
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level, text = len(m.group(1)), m.group(2).strip().strip("*")
            if level == 1 and first_heading and (
                not skip_title or skip_title.lower() in text.lower() or "readiness" in text.lower()
            ):
                first_heading = False
                i += 1
                continue
            first_heading = False
            out.append(Paragraph(_inline(text), S_H2 if level <= 2 else S_H3))
            i += 1
            continue
        first_heading = False

        if re.match(r"^[-*_]{3,}$", stripped):
            i += 1
            continue

        # table
        if "|" in stripped and i + 1 < n and _SEP_RE.match(lines[i + 1].strip()):
            header = _split_row(stripped)
            rows = [header]
            i += 2
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            ncol = len(header)
            rows = [(r + [""] * ncol)[:ncol] for r in rows]
            num = {c for c in range(ncol) if all(_is_numeric_like(r[c]) for r in rows[1:] if r[c])
                   and any(r[c] for r in rows[1:])}
            out.append(_make_table(rows, num))
            out.append(Spacer(1, 6))
            continue

        # bullets
        if re.match(r"^[-*+]\s+", stripped):
            while i < n and re.match(r"^\s*[-*+]\s+", lines[i]):
                txt = re.sub(r"^\s*[-*+]\s+", "", lines[i])
                out.append(Paragraph(_inline(txt), S_BUL, bulletText="\u2022"))
                i += 1
            continue

        # numbered
        if re.match(r"^\d+[.)]\s+", stripped):
            while i < n and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                num_txt = re.match(r"^\s*(\d+)[.)]\s+", lines[i]).group(1)
                txt = re.sub(r"^\s*\d+[.)]\s+", "", lines[i])
                out.append(Paragraph(_inline(txt), S_BUL, bulletText=f"{num_txt}."))
                i += 1
            continue

        # quote
        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(Paragraph(_inline(" ".join(buf)), S_QUOTE))
            continue

        # paragraph (merge consecutive plain lines)
        buf = [stripped]
        i += 1
        while i < n and lines[i].strip() and not re.match(
            r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|>|```|\|)", lines[i].strip()
        ):
            buf.append(lines[i].strip())
            i += 1
        out.append(Paragraph(_inline(" ".join(buf)), S_BODY))
    return out


# ------------------------------------------------------------ page canvas
class _NumberedCanvas(rl_canvas.Canvas):
    doc_no = ""
    revision = "A"
    title = "Production Readiness Report"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved: list[dict] = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved)
        for state in self._saved:
            self.__dict__.update(state)
            self._decorate(total)
            super().showPage()
        super().save()

    def _decorate(self, total: int):
        page = self._pageNumber
        if page == 1:  # cover: footer only
            self._footer(page, total)
            return
        self.saveState()
        self.setStrokeColor(LINE)
        self.setLineWidth(0.6)
        y = PAGE_H - 12 * mm
        self.line(MARGIN_X, y, PAGE_W - MARGIN_X, y)
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(NAVY)
        self.drawString(MARGIN_X, y + 2.5 * mm, "MatriAI  |  " + self.title)
        self.setFont("Helvetica", 8)
        self.setFillColor(GREY)
        self.drawRightString(PAGE_W - MARGIN_X, y + 2.5 * mm, f"{self.doc_no}  |  Rev {self.revision}")
        self.restoreState()
        self._footer(page, total)

    def _footer(self, page: int, total: int):
        self.saveState()
        self.setStrokeColor(LINE)
        self.setLineWidth(0.6)
        self.line(MARGIN_X, 14 * mm, PAGE_W - MARGIN_X, 14 * mm)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(GREY)
        self.drawString(MARGIN_X, 9.5 * mm, "Generated by MatriAI - verify critical quantities against source records.")
        self.drawRightString(PAGE_W - MARGIN_X, 9.5 * mm, f"Page {page} of {total}")
        self.restoreState()


# -------------------------------------------------------------- sections
def _cover(goal: str, meta: dict, doc_no: str, issued: str) -> list:
    f: list = [Spacer(1, 30 * mm)]
    f.append(Paragraph("MatriAI", S_BRAND))
    f.append(Paragraph("Production Readiness Report", S_TITLE))
    f.append(Paragraph("Material availability, quality status and BOM coverage assessment", S_SUB))
    f.append(Spacer(1, 6 * mm))

    pairs = [
        ("Document title", "Production Readiness Report"),
        ("Document no.", doc_no),
        ("Revision", meta.get("revision", "A")),
        ("Date issued", issued),
        ("Prepared by", "MatriAI (automated analysis)"),
        ("Department lens", meta.get("dept_lens", "-") or "-"),
        ("Status", "Draft - requires review and approval"),
        ("Objective", goal or "-"),
        ("Data sources", (
            f"Inventory lines: {meta.get('inventory_lines', 0)}; "
            f"BOM lines: {meta.get('bom_lines', 0)}; "
            f"Indexed document chunks: {meta.get('doc_chunks', 0)}"
        )),
        ("Narrative generated by", meta.get("model") or "Offline (deterministic summary)"),
    ]
    f.append(Paragraph("Document control", S_H3))
    f.append(_kv_table(pairs))
    f.append(Spacer(1, 8 * mm))

    f.append(Paragraph("Review and approval", S_H3))
    rows = [["Role", "Name", "Signature", "Date"],
            ["Prepared by", "", "", ""],
            ["Reviewed by (QA)", "", "", ""],
            ["Approved by", "", "", ""]]
    t = _make_table(rows, widths=[40 * mm, 50 * mm, 45 * mm, CONTENT_W - 135 * mm])
    t.setStyle(TableStyle([("TOPPADDING", (0, 1), (-1, -1), 10), ("BOTTOMPADDING", (0, 1), (-1, -1), 10)]))
    f.append(t)
    f.append(Spacer(1, 6 * mm))
    f.append(Paragraph(
        "This report is a decision-support document. Release or production decisions must be confirmed "
        "by qualified personnel against controlled source records (stock ledger, QC records, certificates).",
        S_NOTE))
    f.append(PageBreak())
    return f


def _appendix_inventory(inv: pd.DataFrame) -> list:
    f: list = [Paragraph("Appendix A - Calculated inventory indicators", S_H2)]
    g = lambda c: float(pd.to_numeric(inv.get(c, 0), errors="coerce").fillna(0).sum())
    total, usable = g("total_qty"), g("usable_stock")
    rows = [
        ["Indicator", "Value", "Share of total"],
        ["Inventory lines", _fmt(len(inv)), ""],
        ["Total quantity", _fmt(total), "100.0%" if total else "n/a"],
        ["Usable quantity", _fmt(usable), _pct(usable, total)],
        ["Reserved", _fmt(g("reserved")), _pct(g("reserved"), total)],
        ["Pending QC", _fmt(g("pending_qc")), _pct(g("pending_qc"), total)],
        ["QC hold", _fmt(g("qc_hold")), _pct(g("qc_hold"), total)],
        ["Rejected", _fmt(g("rejected")), _pct(g("rejected"), total)],
    ]
    f.append(_make_table(rows, {1, 2}, widths=[70 * mm, 50 * mm, CONTENT_W - 120 * mm]))
    f.append(Spacer(1, 6))
    if "stock_status" in inv.columns:
        counts = inv["stock_status"].value_counts()
        rows = [["Stock status", "Lines"]] + [[str(k), _fmt(v)] for k, v in counts.items()]
        f.append(Paragraph("Lines by stock status", S_H3))
        f.append(_make_table(rows, {1}, widths=[70 * mm, 30 * mm]))
    return f


def _appendix_bom(res: pd.DataFrame) -> list:
    f: list = [Paragraph("Appendix B - BOM coverage", S_H2)]
    counts = res["Status"].value_counts() if "Status" in res.columns else pd.Series(dtype=int)
    rows = [["Status", "BOM lines"]] + [[str(k), _fmt(v)] for k, v in counts.items()]
    rows.append(["Total", _fmt(len(res))])
    f.append(_make_table(rows, {1}, widths=[60 * mm, 30 * mm]))
    f.append(Spacer(1, 6))
    short = res[res["Status"] != "Available"].sort_values("Shortage", ascending=False)
    if short.empty:
        f.append(Paragraph("All BOM lines are covered by usable stock under the basis described in Appendix C.", S_BODY))
        return f
    cap = 40
    f.append(Paragraph(f"Lines not fully covered (top {min(cap, len(short))} of {len(short)} by shortage)", S_H3))
    rows = [["WO / Ref", "Grade", "Required Qty", "Usable Stock", "Shortage", "Status"]]
    for _, r in short.head(cap).iterrows():
        rows.append([str(r["WO / Ref"]), str(r["Grade"]), _fmt(r["Required Qty"]),
                     _fmt(r["Usable Stock"]), _fmt(r["Shortage"]), str(r["Status"])])
    f.append(_make_table(rows, {2, 3, 4}))
    return f


def _appendix_basis() -> list:
    f: list = [Paragraph("Appendix C - Basis of preparation and limitations", S_H2)]
    items = [
        "**Usable stock** per lot = Total - Reserved - Pending QC - QC Hold - Rejected, floored at zero.",
        "All quantities are computed deterministically from the uploaded data; the language model is not used for arithmetic.",
        "Each BOM line is compared with the **total usable stock of its grade** (case-insensitive exact grade match). "
        "Stock is not allocated across BOM lines, so several lines of the same grade may each appear covered although "
        "their combined demand exceeds stock.",
        "Document retrieval combines semantic similarity (embedding model with FAISS) and keyword matching; "
        "relevant passages may still be missed or ranked imperfectly, and OCR errors reduce match quality.",
        "Narrative sections may be produced by a language model from the figures above and must be checked against them.",
        "Quantity units are as provided in the source files; no unit conversion is applied.",
        "This is a draft decision-support report. It does not replace inspection, certification or formal release by qualified personnel.",
    ]
    for it in items:
        f.append(Paragraph(_inline(it), S_BUL, bulletText="\u2022"))
    return f


# ------------------------------------------------------------------ main
def build_report_pdf(
    report_md: str,
    goal: str = "",
    inventory: pd.DataFrame | None = None,
    bom_result: pd.DataFrame | None = None,
    meta: dict | None = None,
) -> bytes:
    meta = dict(meta or {})
    now = datetime.now()
    doc_no = meta.get("doc_no") or f"MATRI-PRR-{now:%Y%m%d-%H%M}"
    issued = now.strftime("%d %b %Y, %H:%M")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=MARGIN_X, rightMargin=MARGIN_X,
        topMargin=20 * mm, bottomMargin=20 * mm,
        title="Production Readiness Report", author="MatriAI", subject=doc_no,
    )

    story: list = _cover(goal, meta, doc_no, issued)
    story.append(Paragraph("1. Report", S_H2))
    body = markdown_to_flowables(report_md or "_No report content._", "Production Readiness")
    story.extend(body)

    appendices: list = []
    if inventory is not None and len(inventory) > 0:
        appendices += _appendix_inventory(inventory)
    if bom_result is not None and len(bom_result) > 0:
        appendices += _appendix_bom(bom_result)
    story.append(PageBreak())
    story.extend(appendices)
    story.extend(_appendix_basis())

    class _Canvas(_NumberedCanvas):
        pass

    _Canvas.doc_no = doc_no
    _Canvas.revision = meta.get("revision", "A")

    doc.build(story, canvasmaker=_Canvas)
    return buf.getvalue()
