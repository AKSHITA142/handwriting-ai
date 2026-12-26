"""Handwritten words on the user's own page, where a person would write them.

    heading        first line, in the middle, underlined, one empty line after it (later headings: at the margin)
    text           right of the margin line, never over the right edge
    1. a) -        in the space left of the margin line; the next lines of a point start under its text
    empty lines    between points only if everything still fits on one page
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from ml.handwriting.ballpoint import INK, blue_words
from ml.handwriting.document import Part, _dash, eruku_lines
from ml.handwriting.page import ROOM, SIZE, Placed, _put, fill_rows
from ml.handwriting.trace import S
from ml.layout.compose import Template
from ml.own_page.scan import W, Page

R = 2                              # page.py counts in 150 dpi, the page is 300 dpi
AFTER_MARGIN, BEFORE_MARGIN = 30, 26                # px of white right and left of the margin line
RIGHT = .955                       # of the width: writing ends here


@dataclass
class Row:
    words: list[Placed]
    mark: Placed | None = None     # number or bullet, left of the margin
    heading: str = ""              # "middle" or "left"
    size: float = 1.


def _width(words: list[Placed]) -> int:
    return sum(w.strip.shape[1] for w in words) + sum(w.gap for w in words[:-1])


def _strip(words: list[Placed]) -> np.ndarray:
    parts = []
    for w in words:
        parts += [w.strip, np.full((ROOM, w.gap), 255, np.uint8)]
    return np.concatenate(parts[:-1], 1)


def _rows(parts: list[Part], words: list[list[Placed]], room: int, airy: bool) -> list[Row | None]:
    """What is on every line of the pages, None = an empty line."""
    out: list[Row | None] = []
    for i, (p, ws) in enumerate(zip(parts, words)):
        before = parts[i - 1].how if i else None
        both = before is not None and p.how.marker and before.marker
        if i and (before.heading or p.how.heading or (airy if both else p.how.space)):
            out.append(None)
        if p.how.heading:
            size = min(1.08, .97 * room / _width(ws))
            lines = [ws] if size >= .8 else fill_rows(ws, room)
            out += [Row(ln, None, "left" if i else "middle", max(size, .8) if len(lines) == 1 else 1.) for ln in lines]
            continue
        mark = ws[0] if p.how.marker and len(ws) > 1 else None
        out += [Row(ln, mark if not k else None) for k, ln in enumerate(fill_rows(ws[1:] if mark else ws, room))]
    return out


def write_on(page: Page, images: list[Image.Image], parts: list[Part], seed: int = 7) -> tuple[list[Image.Image], list[str]]:
    """Eruku's pictures of eruku_lines(parts) -> pages, and the text of every line. No word may get lost."""
    lines, _ = blue_words(images, eruku_lines(parts), guess=True)
    flat = [w for line in lines for w in line]
    if [w.text for w in flat] != [w for p in parts for w in p.words]:
        raise ValueError("Some words could not be written. Please try again.")
    words, k = [], 0
    for p in parts:
        words.append([_dash()] * p.dash + flat[k:k + len(p.words)])
        k += len(p.words)
    return place(page, parts, words, seed)


def place(page: Page, parts: list[Part], words: list[list[Placed]], seed: int = 7) -> tuple[list[Image.Image], list[str]]:
    gap = float(np.median(np.diff(page.rows)))
    scale = SIZE / S * min(1.3, max(.7, gap / R / 50))
    x0 = (page.left + AFTER_MARGIN) / R
    width = W * RIGHT / R - x0
    room = int(width / scale / 1.02)
    rows = _rows(parts, words, room, airy=True)
    if len(rows) > len(page.rows):
        rows = _rows(parts, words, room, airy=False)
    rng, ink = random.Random(seed), Template("own", ink=INK)
    pages, written, n = [], [], len(page.rows)
    for i, row in enumerate(rows):
        left = len(page.rows) - n
        if left < 1 or (row and row.heading and left < 3 and i + 1 < len(rows)):     # no heading alone at the bottom
            pages.append(page.image.copy())
            n = 0
        if row is None:
            if n:                                                # no empty line at the top of a page
                n += 1
                written.append("")
            continue
        y = page.rows[n] / R
        s = scale * row.size
        strip = _strip(row.words)
        x = x0 + (width - strip.shape[1] * s) / 2 if row.heading == "middle" else x0 + rng.randint(-2, 4)
        _put(pages[-1], strip, x, y, s, W * RIGHT / R - x, ink, rng, R)
        if row.heading:
            _underline(pages[-1], x * R, y * R + .2 * gap, strip.shape[1] * s * R, rng)
        if row.mark:
            m, space = row.mark.strip, (page.left - BEFORE_MARGIN) / R - 6
            ms = min(s, space / m.shape[1])
            _put(pages[-1], m, 6 + space - m.shape[1] * ms, y, ms, space + 6, ink, rng, R)
        written.append(" ".join(w.text for w in ([row.mark] if row.mark else []) + row.words))
        n += 1
    return pages, written


def _underline(image: Image.Image, x: float, y: float, w: float, rng: random.Random) -> None:
    """One stroke of the same pen, not quite straight."""
    big = 4
    pad, high = 20, 40
    a = Image.new("L", (int(w + 2 * pad) * big, high * big), 0)
    xs = np.linspace(4, w + 2 * pad - 4, 40)
    bow, lean = rng.uniform(-2.5, 2.5), rng.uniform(-2, 2)
    t = np.linspace(-1, 1, 40)
    pts = [(float(px * big), float((high / 2 + bow * (1 - q * q) + lean * q) * big)) for px, q in zip(xs, t)]
    ImageDraw.Draw(a).line(pts, fill=235, width=int(4.5 * big), joint="curve")
    a = a.resize((a.width // big, a.height // big), Image.Resampling.LANCZOS)
    image.paste(Image.new("RGB", a.size, INK), (int(x - pad), int(y - high / 2)), a)
