"""Text -> lines that fit one notebook line each (v1: plain text).

Rules (agreed in planning):
- words never split across lines; a word that does not fit moves to the next line
- only a word longer than a whole line is hyphenated
- blank line in the input = new paragraph (one empty ruled line between paragraphs)
- a short line without a full stop followed by a blank line, or a line starting with '#', = heading
- a line starting with '-', '*', '1.', 'a)' = bullet: marker written on the first line, wrapped lines
  get a hanging indent (indent_px, in 64-px units like every other width here)
Width is estimated from the writer's measured character width, so wrapping matches their
handwriting, not a font.
"""
from __future__ import annotations

import re

BULLET = re.compile(r"^\s*(?:[-*\u2022]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)])\s+")

from ml.core.types import PlannedLine, Run


def text_width(text: str, char_w: float) -> float:
    """Estimated handwritten width (px at 64-px line height)."""
    return len(text) * char_w


def _wrap(words: list[str], capacity: float, char_w: float) -> list[str]:
    lines, cur = [], ""
    max_chars = max(4, int(capacity / char_w))
    for word in words:
        while len(word) > max_chars:                       # only words longer than a full line
            if cur:
                lines.append(cur); cur = ""
            lines.append(word[:max_chars - 1] + "-")
            word = word[max_chars - 1:]
        cand = f"{cur} {word}" if cur else word
        if text_width(cand, char_w) <= capacity:
            cur = cand
        else:
            lines.append(cur); cur = word
    if cur:
        lines.append(cur)
    # widow control: Eruku writes a lone short word badly (smudged, bold), so the last line of a
    # paragraph gets at least 2 words / 12 characters, borrowed from the line above
    while len(lines) >= 2:
        last, prev = lines[-1], lines[-2].split()
        if (len(last.split()) >= 2 and len(last) >= 12) or len(prev) < 3 or prev[-1].endswith("-"):
            break
        moved = f"{prev[-1]} {last}"
        if text_width(moved, char_w) > capacity:
            break
        lines[-2], lines[-1] = " ".join(prev[:-1]), moved
    return lines


def _is_heading(par: str) -> bool:
    if BULLET.match(par):
        return False
    return par.startswith("#") or (len(par) <= 60 and "\n" not in par
                                   and not par.rstrip().endswith((".", "?", "!", ",", ";", ":")))


def plan_lines(text: str, capacity_px: float, char_w: float) -> list[PlannedLine]:
    """capacity_px: usable line width in px at 64-px line height."""
    text = text.replace("\r\n", "\n").replace("\t", " ")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[PlannedLine] = []
    for bi, par in enumerate(paragraphs):
        source_lines = par.split("\n")                               # single newline = forced break
        whole = len(source_lines) == 1 and _is_heading(par)          # a short line on its own = heading
        for li, source_line in enumerate(source_lines):
            # "# Title" heads only its own line, so "# Title\ntext\n- bullet" typed without blank lines works
            heading = whole or source_line.lstrip().startswith("#")
            source_line = source_line.strip().lstrip("#").strip() if heading else source_line
            m = BULLET.match(source_line) if not heading else None
            if m:
                marker = m.group(0).strip()
                marker = "-" if marker in ("*", "\u2022") else marker
                indent = text_width(marker + " ", char_w)
                lines = _wrap(source_line[m.end():].split(), capacity_px - indent, char_w)
                for k, line in enumerate(lines):
                    out.append(PlannedLine(runs=[Run("text", f"{marker} {line}" if k == 0 else line)],
                                           indent_px=0 if k == 0 else int(indent), block_index=bi))
                continue
            words = source_line.split()
            for k, line in enumerate(_wrap(words, capacity_px, char_w)):
                out.append(PlannedLine(runs=[Run("text", line)], is_heading=heading, block_index=bi))
        if bi < len(paragraphs) - 1:
            out.append(PlannedLine(runs=[], block_index=bi))         # empty ruled line between paragraphs
    return out
