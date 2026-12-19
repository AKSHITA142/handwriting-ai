"""Digital PDF (has a text layer) -> blocks, with pdfplumber. No GPU, ~0.1 s/page.

Font size and boldness give headings, vertical gaps give paragraphs, leading glyphs give bullets.
Running headers/footers and page numbers are dropped. Tables become 'table' blocks (written in v2).
A page with (almost) no text layer is reported as scanned so the caller can OCR it.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter

from ml.content.blocks import BULLET_RE, clean_text
from ml.core.types import Block

MIN_CHARS_DIGITAL = 25          # fewer extractable characters than this = scanned page


SYMBOL_FONT_FIX = {"\ufb01": "->", "fi": "->", "\u00ae": "->", "\u00ac": "<-", "\u00b1": "+-", "\u00b4": "x"}


def _fix_symbol(w: dict) -> dict:
    """Arrows etc. drawn with the old 'Symbol' font come out as wrong letters (an arrow reads as 'fi')."""
    if "symbol" in str(w.get("fontname", "")).lower():
        t = w["text"]
        w = dict(w, text=SYMBOL_FONT_FIX.get(t, "".join(SYMBOL_FONT_FIX.get(c, c) for c in t)))
    return w


def _lines_of(words: list[dict], page_width: float) -> list[dict]:
    """Words -> visual lines in reading order.
    - a line = words whose vertical centres agree; split where the horizontal gap is a column gutter
    - subscripts/superscripts (smaller and shifted, like the 2 in CO2) join the line they touch and
      are glued to the word before them
    - two-column pages are read left column first, then right (full-width lines such as a title
      separate the sections)"""
    if not words:
        return []
    words = [_fix_symbol(w) for w in words]
    med = statistics.median(w.get("size", 10) for w in words)
    big = [w for w in words if w.get("size", med) >= 0.9 * med]
    small = [w for w in words if w.get("size", med) < 0.9 * med]
    cy = lambda w: (w["top"] + w["bottom"]) / 2

    def group(ws: list[dict]) -> list[dict]:
        bands: list[list[dict]] = []
        for w in sorted(ws, key=cy):
            if bands and abs(cy(w) - statistics.mean(cy(x) for x in bands[-1])) < 0.45 * max(w.get("size", med), 1):
                bands[-1].append(w)
            else:
                bands.append([w])
        segs: list[list[dict]] = []
        for band in bands:
            band.sort(key=lambda w: w["x0"])
            seg = [band[0]]
            for prev, w in zip(band, band[1:]):
                is_marker = len(seg) == 1 and (len(prev["text"]) <= 3 or prev["text"].startswith("(cid:"))
                if w["x0"] - prev["x1"] > 1.5 * med and not is_marker:   # column gutter (not "•   text")
                    segs.append(seg); seg = []
                seg.append(w)
            segs.append(seg)
        return [{"words": s, "top": min(w["top"] for w in s), "bottom": max(w["bottom"] for w in s),
                 "x0": s[0]["x0"], "x1": s[-1]["x1"]} for s in segs]

    lines = group(big)
    orphans = []
    for w in small:
        host = [L for L in lines if L["top"] - 0.6 * med <= cy(w) <= L["bottom"] + 0.6 * med
                and L["x0"] - med <= w["x0"] <= L["x1"] + med]
        if host:
            L = min(host, key=lambda L: abs((L["top"] + L["bottom"]) / 2 - cy(w)))
            L["words"].append(dict(w, script=True)); L["x1"] = max(L["x1"], w["x1"])
        else:
            orphans.append(w)                                    # genuinely small text (caption, header)
    lines += group(orphans)
    for L in lines:
        ws = sorted(L["words"], key=lambda w: w["x0"])
        text = ws[0]["text"]
        for prev, w in zip(ws, ws[1:]):
            glued = (w.get("script") or prev.get("script")) and w["x0"] - prev["x1"] < 0.25 * med
            text += ("" if glued else " ") + w["text"]
        L["text"] = text
        main = [w for w in ws if not w.get("script")] or ws
        L["size"] = statistics.median(w.get("size", 10) for w in main)
        L["bold"] = sum("bold" in str(w.get("fontname", "")).lower() for w in main) > len(main) / 2
    return _reading_order(lines, page_width)


def _reading_order(lines: list[dict], page_width: float) -> list[dict]:
    lines = sorted(lines, key=lambda L: (L["top"], L["x0"]))
    mid = page_width / 2
    left = [L for L in lines if L["x1"] < mid + 5]
    right = [L for L in lines if L["x0"] > mid - 5]
    if len(left) < 4 or len(right) < 4:
        return lines
    out, sec_l, sec_r = [], [], []
    for L in lines:
        if L in left:
            sec_l.append(L)
        elif L in right:
            sec_r.append(L)
        else:                                                    # full-width line ends a section
            out += sec_l + sec_r + [L]; sec_l, sec_r = [], []
    return out + sec_l + sec_r


def _running_lines(pages_lines: list[list[dict]], page_h: list[float]) -> set[str]:
    """Text that repeats at the top/bottom of most pages (book title, chapter name)."""
    if len(pages_lines) < 3:
        return set()
    c = Counter()
    for lines, h in zip(pages_lines, page_h):
        edge = {re.sub(r"\d+", "#", L["text"]) for L in lines if L["top"] < 0.08 * h or L["bottom"] > 0.92 * h}
        c.update(edge)
    return {t for t, n in c.items() if n >= 0.6 * len(pages_lines)}


def extract_pdf_digital(path: str) -> tuple[list[Block], list[int], int, list[str]]:
    """Returns (blocks, scanned_page_indexes, n_pages, notes)."""
    import pdfplumber

    notes: list[str] = []
    with pdfplumber.open(path) as pdf:
        n_pages = len(pdf.pages)
        per_page, heights, tables_per_page, scanned, page_w = [], [], [], [], []
        for i, page in enumerate(pdf.pages):
            heights.append(page.height); page_w.append(page.width)
            if len((page.extract_text() or "").strip()) < MIN_CHARS_DIGITAL:
                scanned.append(i); per_page.append([]); tables_per_page.append([])
                continue
            tables = []
            try:
                for t in page.find_tables():
                    rows = t.extract()
                    if rows and len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                        tables.append((t.bbox, rows))
            except Exception as e:                                    # broken table geometry: ignore tables
                notes.append(f"page {i + 1}: table detection failed ({e.__class__.__name__})")
            def outside(w, boxes=[b for b, _ in tables]):
                cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
                return not any(x0 <= cx <= x1 and t0 <= cy <= t1 for x0, t0, x1, t1 in boxes)
            words = [w for w in page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False)
                     if outside(w)]
            per_page.append(_lines_of(words, page.width)); tables_per_page.append(tables)

    running = _running_lines([p for p in per_page if p], [h for p, h in zip(per_page, heights) if p])
    all_sizes = [L["size"] for p in per_page for L in p]
    body = statistics.median(all_sizes) if all_sizes else 10.0

    blocks: list[Block] = []
    for i, lines in enumerate(per_page):
        h = heights[i]
        events = [("line", L["top"], L) for L in lines]
        for bbox, rows in tables_per_page[i]:                     # insert each table before the first line below it
            k = next((j for j, e in enumerate(events) if e[0] == "line" and e[1] > bbox[1]), len(events))
            events.insert(k, ("table", bbox[1], rows))
        gaps = [b["top"] - a["bottom"] for a, b in zip(lines, lines[1:]) if b["top"] > a["bottom"]]
        # gap between lines inside a paragraph = the small common gap (the median is pulled up on pages
        # with many headings and bullets)
        normal_gap = sorted(gaps)[len(gaps) // 4] if gaps else body * 0.4
        def col_right(L, pw=page_w[i]):                           # right edge of this line's column
            return max(M["x1"] for M in lines if abs(M["x0"] - L["x0"]) < 0.25 * pw)
        prev = None
        for kind, _, item in events:
            if kind == "table":
                blocks.append(Block("table", item, height_in_lines=len(item) + 1)); prev = None
                continue
            L = item
            text = clean_text(L["text"])
            if not text:
                continue
            at_edge = L["top"] < 0.08 * h or L["bottom"] > 0.92 * h
            if at_edge and (re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", text.lower())
                            or re.sub(r"\d+", "#", L["text"]) in running):
                continue                                              # page number / running header
            heading = (L["size"] >= body * 1.15 or (L["bold"] and len(text) <= 80)) and len(text) <= 120
            bullet = bool(BULLET_RE.match(text))
            was_heading = prev is not None and prev["kind"] == "heading"
            new_par = (prev is None or bullet or heading != was_heading
                       or (prev["ends_sentence"] and prev["x1"] < prev["col_right"] - body * 4)   # short last line
                       or L["top"] - prev["bottom"] > normal_gap * 1.6 + 1
                       or abs(L["size"] - prev["size"]) > 0.5
                       or (L["x0"] - prev["x0"] > body * 1.2 and prev["kind"] != "bullet"))  # first-line indent
            if (not new_par and prev["kind"] == "bullet" and L["x0"] > prev["x0"] + 2):
                pass                                                  # wrapped bullet text
            elif not new_par and prev["kind"] == "bullet":
                new_par = True
            if new_par:
                kind_ = "heading" if heading else "bullet" if bullet else "paragraph"
                blocks.append(Block(kind_, text))
                prev = {"kind": kind_, "x0": L["x0"], "bottom": L["bottom"], "size": L["size"]}
            else:
                last = blocks[-1]
                last.content = last.content[:-1] + text if last.content.endswith("-") and text[:1].islower() \
                    else f"{last.content} {text}"                     # join soft-wrapped lines, undo hyphenation
                prev["bottom"] = L["bottom"]
            prev["x1"] = L["x1"]; prev["col_right"] = col_right(L); prev["ends_sentence"] = text.endswith((".", "?", "!", ":", '."'))
    return blocks, scanned, n_pages, notes
