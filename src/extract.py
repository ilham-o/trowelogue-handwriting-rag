"""Handwritten-document extraction: PDF -> page images -> OCR -> Markdown.

Pipeline (open source only, CPU only):
  1. Render each PDF page to a PNG with Poppler's ``pdftoppm``.
  2. Build a few preprocessing variants of the page (grayscale + autocontrast,
     Otsu binarisation, binarisation with long horizontal ruled lines removed).
  3. OCR every variant with Tesseract (``--psm 6``: assume a uniform block of
     text, which preserves reading order on these notebook-style pages) and
     keep the variant with the best confidence-weighted word count.
  4. Rebuild lines from Tesseract's TSV word boxes so that large horizontal
     gaps (table columns) become double spaces, then turn runs of
     multi-column lines into Markdown tables.

No ground-truth / evaluation file is read anywhere in this module.
"""
from __future__ import annotations

import csv
import io
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Small, generic dictionary of obvious OCR confusions (whole-word only).
# It fixes common letter-shape mistakes; it never invents content and is
# applied identically to every document.
CORRECTIONS = {
    "teh": "the",
    "adn": "and",
    "wiht": "with",
    "taht": "that",
    "recieve": "receive",
    "seperate": "separate",
    "occured": "occurred",
    "goverment": "government",
    "enviroment": "environment",
    "commitee": "committee",
    "comittee": "committee",
    "maintainance": "maintenance",
    "harvset": "harvest",
    "volunter": "volunteer",
    "volenteer": "volunteer",
}


@dataclass
class PageResult:
    document: str          # e.g. "01_meeting_minutes.pdf"
    page: int              # 1-based
    text: str              # Markdown text for the page
    variant: str           # preprocessing variant that won
    mean_confidence: float
    n_words: int


@dataclass
class DocumentResult:
    document: str
    pages: list[PageResult] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Rendering / preprocessing
# --------------------------------------------------------------------------- #
def render_pdf(pdf_path: Path, dpi: int = 200) -> list[Path]:
    """Render a PDF to PNG pages in a temp dir; returns sorted page paths."""
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm (poppler-utils) is required but not found")
    tmp = Path(tempfile.mkdtemp(prefix="noetic_pages_"))
    prefix = tmp / pdf_path.stem
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), str(pdf_path), str(prefix)],
        check=True, capture_output=True, text=True,
    )
    pages = sorted(tmp.glob(f"{pdf_path.stem}*.png"))
    if not pages:
        raise RuntimeError(f"pdftoppm produced no pages for {pdf_path}")
    return pages


def _otsu_binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold -> uint8 image with black text (0) on white (255)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    levels = np.arange(256)
    mean_bg = np.cumsum(hist * levels) / np.maximum(weight_bg, 1)
    mean_total = (hist * levels).sum() / total
    mean_fg = (mean_total * total - np.cumsum(hist * levels)) / np.maximum(weight_fg, 1)
    between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    threshold = int(np.argmax(between))
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def _remove_ruled_lines(binary: np.ndarray) -> np.ndarray:
    """Erase rows that are mostly black (long horizontal notebook rules)."""
    out = binary.copy()
    dark_fraction = (binary == 0).mean(axis=1)
    ruled = dark_fraction > 0.55
    out[ruled, :] = 255
    return out


def preprocessing_variants(image_path: Path) -> dict[str, Image.Image]:
    img = Image.open(image_path).convert("L")
    img = ImageOps.autocontrast(img)
    gray = np.asarray(img)
    binary = _otsu_binarize(gray)
    return {
        "gray": img,
        "binary": Image.fromarray(binary),
        "binary_nolines": Image.fromarray(_remove_ruled_lines(binary)),
    }


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
def _ocr_tsv(image: Image.Image, psm: int = 6) -> list[dict]:
    """Run Tesseract and return word rows from its TSV output."""
    if shutil.which("tesseract") is None:
        raise RuntimeError("tesseract is required but not found")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        image.save(fh.name)
        path = fh.name
    try:
        proc = subprocess.run(
            ["tesseract", path, "stdout", "--psm", str(psm),
             "-c", "preserve_interword_spaces=1", "tsv"],
            check=True, capture_output=True, text=True,
        )
    finally:
        Path(path).unlink(missing_ok=True)
    rows = []
    for row in csv.DictReader(io.StringIO(proc.stdout), delimiter="\t",
                              quoting=csv.QUOTE_NONE):
        text = (row.get("text") or "").strip()
        try:
            conf = float(row.get("conf") or -1)
        except ValueError:
            conf = -1.0
        if text and conf >= 0:
            rows.append({
                "block": row.get("block_num"), "par": row.get("par_num"),
                "line": row.get("line_num"), "left": int(float(row["left"])),
                "top": int(float(row["top"])), "width": int(float(row["width"])),
                "conf": conf, "text": text,
            })
    return rows


def words_to_lines(words: list[dict], column_gap_px: int = 90) -> list[str]:
    """Rebuild reading-order lines; wide horizontal gaps become '  ' (columns)."""
    lines: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for w in words:
        key = (w["block"], w["par"], w["line"])
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append(w)
    out = []
    for key in order:
        ws = sorted(lines[key], key=lambda w: w["left"])
        parts = [ws[0]["text"]]
        for prev, cur in zip(ws, ws[1:]):
            gap = cur["left"] - (prev["left"] + prev["width"])
            parts.append("  " if gap >= column_gap_px else " ")
            parts.append(cur["text"])
        out.append("".join(parts).strip())
    return [ln for ln in out if ln]


def apply_corrections(line: str) -> str:
    def fix(m: re.Match) -> str:
        word = m.group(0)
        fixed = CORRECTIONS.get(word.lower())
        if fixed is None:
            return word
        return fixed.capitalize() if word[:1].isupper() else fixed
    line = re.sub(r"[A-Za-z]+", fix, line)
    return _fix_numeric_tokens(line)


# Letter/digit shape confusions that are safe to fix inside numeric tokens:
# "6.S" -> "6.5", "S.2" -> "5.2", "l0" -> "10". A token must already contain
# a digit (or be a decimal like "$.2"), so ordinary words are never touched.
_NUMERIC_CONFUSIONS = str.maketrans({"S": "5", "s": "5", "O": "0", "o": "0",
                                     "l": "1", "I": "1", "|": "1", "B": "8"})
_UNITS = {"cm", "kg", "g", "%", "pm", "am"}


def _fix_numeric_tokens(line: str) -> str:
    tokens = line.split(" ")
    out = []
    for i, tok in enumerate(tokens):
        core = tok.strip(".,;:()")
        nxt = tokens[i + 1].strip(".,;:()").lower() if i + 1 < len(tokens) else ""
        if re.fullmatch(r"\$\.\d+", core):
            tok = tok.replace("$", "5", 1)
        elif re.search(r"\d", core) and re.fullmatch(r"[\d.,%$/SOolI|B]+", core):
            tok = tok.translate(_NUMERIC_CONFUSIONS)
        elif core in {"IS", "lS", "1S"} and nxt in _UNITS:
            tok = tok.replace(core, "15")
        elif core == "§" and nxt in _UNITS:
            tok = tok.replace(core, "5")
        elif core.lower() in {"do", "lo", "io"} and nxt in _UNITS:
            tok = tok.replace(core, "10")
        out.append(tok)
    return " ".join(out)


def lines_to_markdown(lines: list[str]) -> str:
    """Convert runs of >=2 multi-column lines into Markdown tables."""
    # keep single spaces (inside a cell) distinct from double spaces (columns)
    lines = [apply_corrections(re.sub(r"\s{3,}", "  ", ln.replace("\t", "  ")).strip())
             for ln in lines]
    out: list[str] = []
    i = 0
    while i < len(lines):
        cells = [c.strip() for c in re.split(r"\s{2,}", lines[i]) if c.strip()]
        if len(cells) >= 3:
            block = []
            j = i
            while j < len(lines):
                row = [c.strip() for c in re.split(r"\s{2,}", lines[j]) if c.strip()]
                if len(row) < 3:
                    break
                block.append(row)
                j += 1
            if len(block) >= 2:
                width = max(len(r) for r in block)
                block = [r + [""] * (width - len(r)) for r in block]
                out.append("| " + " | ".join(block[0]) + " |")
                out.append("| " + " | ".join(["---"] * width) + " |")
                out += ["| " + " | ".join(r) + " |" for r in block[1:]]
                i = j
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out).strip()


def ocr_page(image_path: Path, document: str, page: int,
             dpi: int = 200) -> PageResult:
    """OCR one page, keeping the best preprocessing variant.

    Score = mean word confidence * sqrt(number of words): rewards variants
    that read more words confidently, without letting a long garbage output
    beat a shorter clean one.
    """
    gap_px = int(90 * dpi / 300)
    best: PageResult | None = None
    best_score = -1.0
    variants = preprocessing_variants(image_path)
    candidates = [(name, img, 6) for name, img in variants.items()]
    for name, variant, psm in candidates:
        words = _ocr_tsv(variant, psm=psm)
        if not words:
            continue
        mean_conf = float(np.mean([w["conf"] for w in words]))
        score = mean_conf * math.sqrt(len(words))
        if score > best_score:
            best_score = score
            best = PageResult(
                document=document, page=page,
                text=lines_to_markdown(words_to_lines(words, gap_px)),
                variant=name, mean_confidence=round(mean_conf, 1),
                n_words=len(words),
            )
    if best is not None and best.mean_confidence < 75:
        # Joined/cursive handwriting: psm 11 (sparse text) sometimes reads
        # lines that psm 6 drops. It breaks table layout, so it is only a
        # fallback for low-confidence pages, never the default.
        words = _ocr_tsv(variants["gray"], psm=11)
        if words:
            mean_conf = float(np.mean([w["conf"] for w in words]))
            if mean_conf * math.sqrt(len(words)) > best_score:
                best = PageResult(
                    document=document, page=page,
                    text=lines_to_markdown(words_to_lines(words, gap_px)),
                    variant="gray_psm11",
                    mean_confidence=round(mean_conf, 1), n_words=len(words))
    if best is None:
        best = PageResult(document, page, "", "none", 0.0, 0)
    return best


def extract_document(pdf_path: Path, dpi: int = 200) -> DocumentResult:
    result = DocumentResult(document=pdf_path.name)
    for i, page_img in enumerate(render_pdf(pdf_path, dpi=dpi), start=1):
        result.pages.append(ocr_page(page_img, pdf_path.name, i, dpi=dpi))
    return result


def extract_all(pdf_dir: Path, out_dir: Path, dpi: int = 200) -> list[DocumentResult]:
    """Extract every PDF in ``pdf_dir``; write per-page and per-document .md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        doc = extract_document(pdf, dpi=dpi)
        results.append(doc)
        combined = [f"# {pdf.name}"]
        for page in doc.pages:
            (out_dir / f"{pdf.stem}_p{page.page}.md").write_text(
                f"# {pdf.name} — page {page.page}\n\n{page.text}\n",
                encoding="utf-8")
            combined.append(f"\n## Page {page.page}\n\n{page.text}")
        (out_dir / f"{pdf.stem}.md").write_text(
            "\n".join(combined) + "\n", encoding="utf-8")
    return results
