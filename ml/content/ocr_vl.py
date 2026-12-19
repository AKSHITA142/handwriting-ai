"""Photos, screenshots and scanned PDF pages -> blocks, with PaddleOCR-VL (Apache-2.0).

PaddleOCR-VL does layout detection + reading order + recognition in one call and labels every
region (doc_title, paragraph_title, text, table, display_formula, image, header, footer, ...).
We only map those labels onto our Block kinds; nothing here depends on Eruku.
"""
from __future__ import annotations

import html
import re
from typing import Any

from ml.content.blocks import BULLET_RE, clean_text
from ml.core.types import Block

LABEL_TO_KIND = {
    "doc_title": "heading", "paragraph_title": "heading",
    "text": "paragraph", "abstract": "paragraph", "content": "paragraph", "reference_content": "paragraph",
    "reference": "paragraph", "vertical_text": "paragraph", "algorithm": "paragraph", "list": "paragraph",
    "table": "table",
    "display_formula": "math", "formula": "math",
    "image": "diagram", "chart": "diagram", "figure": "diagram", "seal": "diagram",
}
DROP = {"header", "footer", "number", "footnote", "aside_text", "header_image", "footer_image",
        "formula_number", "figure_title", "vision_footnote", "table_title", "chart_title"}

_pipeline = None


def load_pipeline(**kw):
    """Loads once (~1.5 GB of weights on first run). kw goes to PaddleOCRVL(...)."""
    global _pipeline
    if _pipeline is None:
        from paddleocr import PaddleOCRVL
        _pipeline = PaddleOCRVL(**kw)
    return _pipeline


def _items(res: Any) -> list[tuple[str, str]]:
    """(label, content) pairs from one PaddleOCR-VL result, whatever its exact object shape."""
    data = None
    for get in (lambda r: r.json["res"], lambda r: r.json, lambda r: r["res"], lambda r: r):
        try:
            d = get(res)
            if "parsing_res_list" in d:
                data = d; break
        except Exception:
            continue
    if data is None:
        raise ValueError("PaddleOCR-VL result has no parsing_res_list")
    out = []
    for it in data["parsing_res_list"]:
        if isinstance(it, dict):
            lab, con = it.get("block_label") or it.get("label"), it.get("block_content") or it.get("content")
        else:
            lab = getattr(it, "label", None) or getattr(it, "block_label", None)
            con = getattr(it, "content", None) or getattr(it, "block_content", None)
        out.append((str(lab or "text"), str(con or "")))
    return out


def html_table_rows(s: str) -> list[list[str]]:
    rows = []
    for tr in re.findall(r"<tr.*?>(.*?)</tr>", s, flags=re.S | re.I):
        cells = re.findall(r"<t[dh].*?>(.*?)</t[dh]>", tr, flags=re.S | re.I)
        rows.append([clean_text(html.unescape(re.sub(r"<.*?>", "", c))) for c in cells])
    return rows


def _strip_markdown(s: str) -> str:
    s = re.sub(r"^#+\s*", "", s.strip())
    s = re.sub(r"(\*\*|__)(.*?)\1", r"\2", s)
    return re.sub(r"(?<!\w)[*_](.*?)[*_](?!\w)", r"\1", s)


def items_to_blocks(items: list[tuple[str, str]]) -> list[Block]:
    blocks: list[Block] = []
    for label, content in items:
        if label in DROP or not content.strip():
            continue
        kind = LABEL_TO_KIND.get(label, "paragraph")
        if kind == "table":
            rows = html_table_rows(content)
            blocks.append(Block("table", rows or content, height_in_lines=len(rows) + 1 if rows else 2))
        elif kind in ("math", "diagram"):
            blocks.append(Block(kind, content.strip()))
        elif kind == "heading":
            blocks.append(Block("heading", clean_text(_strip_markdown(content))))
        else:
            # one region can hold a list ("- a\n- b") or several paragraphs
            buf: list[str] = []
            def flush():
                if buf:
                    blocks.append(Block("paragraph", clean_text(_strip_markdown(" ".join(buf))))); buf.clear()
            for raw in content.split("\n"):
                if not raw.strip():
                    flush(); continue
                if BULLET_RE.match(raw):
                    flush(); blocks.append(Block("bullet", clean_text(_strip_markdown(raw))))
                elif blocks and blocks[-1].kind == "bullet" and not buf and raw[:1].isspace():
                    blocks[-1].content += " " + clean_text(raw)
                else:
                    buf.append(raw.strip())
            flush()
    # undo hyphenation at line ends ("photo- synthesis") that OCR keeps inside a paragraph
    for b in blocks:
        if isinstance(b.content, str):
            b.content = re.sub(r"(\w)- (\w)", lambda m: m.group(1) + m.group(2) if m.group(2).islower()
                               else m.group(0), b.content)
    return [b for b in blocks if not isinstance(b.content, str) or b.content]


_META = re.compile(r"\b(updated|posted|published|min read|share|advertisement|sponsored|sign in|log in|"
                   r"subscribe|cookies?|read more|click here|follow us)\b", re.I)
_SIDE_HEADING = re.compile(r"^(related|advertisement|you may also like|recommended|popular|trending|comments|"
                           r"share this|tags|categories|table of contents|contents)\b", re.I)


def _is_ui_bit(b: Block) -> bool:
    """A short label with no sentence punctuation: menu items, sidebar links, buttons."""
    t = b.content if isinstance(b.content, str) else ""
    return b.kind == "paragraph" and len(t.split()) <= 4 and not t.rstrip().endswith((".", "?", "!", ":", ";"))


def tidy_ocr_blocks(blocks: list[Block]) -> list[Block]:
    """Screenshots and photos of web pages carry clutter a student would never copy into notes.
    Users can still edit the extracted text in the app before generating, so this stays conservative."""
    out: list[Block] = []
    skipping = False                                     # inside a sidebar section ("Related topics")
    for b in blocks:
        t = b.content if isinstance(b.content, str) else ""
        if b.kind == "heading":
            skipping = bool(_SIDE_HEADING.match(t))
            if skipping:
                continue
        elif skipping and (_is_ui_bit(b) or b.kind == "bullet"):
            continue
        else:
            skipping = False
        if b.kind == "paragraph" and len(t) < 60 and _META.search(t):
            continue                                     # "Updated 2 days ago - 5 min read"
        out.append(b)
    # runs of 2+ short labels (nav menus, link lists) -> drop
    keep = [True] * len(out)
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and _is_ui_bit(out[j]):
            j += 1
        if j - i >= 2:
            for k in range(i, j):
                keep[k] = False
        i = max(j, i + 1)
    out = [b for b, k in zip(out, keep) if k]
    # a list item whose bullet dot was missed: a one-sentence paragraph between two bullets
    for k in range(1, len(out) - 1):
        b = out[k]
        if (b.kind == "paragraph" and out[k - 1].kind == "bullet" and out[k + 1].kind == "bullet"
                and len(b.content) < 150):
            b.kind, b.content = "bullet", "- " + b.content
    return out


def ocr_images(images: list, pipeline=None) -> tuple[list[Block], list[str]]:
    """images: file paths or numpy RGB arrays (one per page). Returns (blocks, notes)."""
    import numpy as np
    pipe = pipeline or load_pipeline()
    blocks, notes = [], []
    for i, img in enumerate(images):
        inp = img if isinstance(img, str) else np.ascontiguousarray(np.asarray(img)[:, :, ::-1])   # RGB -> BGR
        for res in pipe.predict(inp):
            page_blocks = tidy_ocr_blocks(items_to_blocks(_items(res)))
            if not page_blocks:
                notes.append(f"image {i + 1}: no text found")
            blocks += page_blocks
    return blocks, notes
