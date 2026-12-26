"""Fill notebook pages word by word, like a person: write until the next word does not fit, then go down.

The lines Eruku wrote do not decide where a page line ends. Words are never cut and never stretched.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from ml.handwriting import soft_pen
from ml.handwriting.trace import S, TracedWord, line_sheet, pick_words, trace_all
from ml.layout import compose

SIZE = 0.9377               # page size of the letters: 1 = one px at 150 dpi per px of Eruku's 64-px line
LOWEST, FAR = 226, 28       # rows: the small letters never end lower; and never this much off the other lines
BASE, ROOM = 190, 330       # every word sits on row BASE of a ROOM-high strip
PAPER_END = 25              # white kept at the right edge of the page
BLUE = (34, 62, 150)


@dataclass
class Placed:
    text: str
    strip: np.ndarray       # grey, ROOM rows
    gap: int                # white after it


def baseline(g: np.ndarray, usual: int | None = None) -> int:
    """Bottom of the small letters: where the ink per row drops most.
    usual: that of the other lines. Under long bars of t the ink drops too: far from the usual one it is not the bottom."""
    q = np.convolve((g < 160).sum(1).astype(float), np.ones(9) / 9, "same")
    drop = q[:-12] - q[12:]
    found = int(drop[90:LOWEST - 6].argmax() + 96)
    if usual is None or abs(found - usual) <= FAR:
        return found
    top = max(90, usual - FAR - 6)
    return int(drop[top:usual + FAR - 5].argmax() + top + 6)


def _grey(words: list[TracedWord]) -> np.ndarray:
    ink = np.concatenate([w.ink for w in words], 1)
    return np.clip(255 * (1 - ink / max(float(ink.max()), 1e-6)), 0, 255).astype(np.uint8)


def usual_baseline(lines: list[list[TracedWord]]) -> int | None:
    """The height one person's lines have in common; None with too few lines to know."""
    return int(np.median([baseline(_grey(words)) for words in lines])) if len(lines) > 2 else None


def line_words(words: list[TracedWord], usual: int | None = None) -> list[Placed]:
    """One traced line -> its words, all on the same height, with the gaps Eruku left between them."""
    grey = _grey(words)
    base = baseline(grey, usual)
    out, x, last = [], 0, None
    for w in words:
        a = grey[:, x:x + w.ink.shape[1]]
        xs = np.flatnonzero((a < 200).any(0))
        if len(xs):
            strip = np.full((ROOM, xs[-1] - xs[0] + 1), 255, np.uint8)
            o = BASE - base
            c = a[max(0, -o):, xs[0]:xs[-1] + 1][:ROOM - max(0, o)]
            strip[max(0, o):max(0, o) + len(c)] = c
            if last is not None:
                out[-1].gap = x + int(xs[0]) - last
            out.append(Placed(w.text, strip, 160))
            last = x + int(xs[-1])
        x += w.ink.shape[1]
    return out


def fill_rows(words: list[Placed], room: int) -> list[list[Placed]]:
    rows, cur, width = [], [], 0
    for w in words:
        need = w.strip.shape[1] + (cur[-1].gap if cur else 0)
        if cur and width + need > room:
            rows.append(cur)
            cur, width, need = [], 0, w.strip.shape[1]
        cur.append(w)
        width += need
    return rows + ([cur] if cur else [])


def flow_pages(paragraphs: list[list[Placed]], template: str = "ruled", size: float = SIZE,
               seed: int = 7) -> tuple[list[Image.Image], list[str]]:
    """Pages, and the text of every page line ('' = the empty line between paragraphs)."""
    t = replace(compose.TEMPLATES[template], ink=BLUE)
    r, rng = compose.RENDER, random.Random(seed)
    scale = size / S
    x0 = t.margin_x + 12 if t.margin_line else t.margin_x
    width = compose.A4[0] - x0 - PAPER_END
    room = int(width / scale / 1.02)
    per_page = (compose.A4[1] - t.top - t.bottom) // t.rule_gap + 1
    rows: list[list[Placed] | None] = []
    for p in paragraphs:
        rows += [*fill_rows(p, room), None]
    rows = rows[:-1]
    pages, written, n = [], [], per_page
    for row in rows:
        if n >= per_page:
            pages.append(compose._blank_page(t, r))
            n = 0
            if row is None:                                      # no empty line at the top of a page
                continue
        if row is not None:
            strip = np.full((ROOM, sum(w.strip.shape[1] for w in row) + sum(w.gap for w in row[:-1])), 255, np.uint8)
            x = 0
            for w in row:
                strip[:, x:x + w.strip.shape[1]] = w.strip
                x += w.strip.shape[1] + w.gap
            _put(pages[-1], strip, x0 + rng.randint(-3, 3), t.top + n * t.rule_gap, scale, width, t, rng, r)
        written.append(" ".join(w.text for w in row) if row else "")
        n += 1
    return pages, written


def _put(page, strip, x, rule_y, scale, width, t, rng, r) -> None:
    """compose._place with a known baseline (it guesses one, badly for thin strokes)."""
    s = scale * r * rng.uniform(.98, 1.02)
    w, h = strip.shape[1], strip.shape[0]
    s = min(s, width * r / w)                                    # one very long word: smaller, never cut
    im = Image.fromarray(strip).resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    im = im.rotate(rng.uniform(-.35, .35), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    g = np.array(im)
    alpha = np.clip((232.0 - g) * (255 / 172), 0, 255).astype(np.uint8)
    y = rule_y * r - round(BASE * g.shape[0] / ROOM) - 2 * r + round(rng.uniform(-1.2, 1.2) * r)
    page.paste(Image.new("RGB", im.size, t.ink), (int(x * r), int(y)), Image.fromarray(alpha))


def make_pages(images: list[Image.Image], paragraphs: list[list[str]], reader,
               pen: str = "old") -> tuple[list[Image.Image], list[str]]:
    """Eruku's lines -> blue pen -> filled pages, and the text of every page line. No word may get lost."""
    texts, traced = [t for p in paragraphs for t in p], []
    for k in range(0, len(texts), 12):                           # 12 lines at a time keeps the memory small
        part = images[k:k + 12], texts[k:k + 12]
        if pen == "new":
            traced += soft_pen.trace_words(*part, reader)
        else:
            sheet = line_sheet(*part)
            traced += pick_words(sheet, part[1], trace_all(sheet), reader)
    paras, k = [], 0
    for p in paragraphs:
        paras.append([w for line in traced[k:k + len(p)] for w in line_words(line)])
        k += len(p)
    pages, rows = flow_pages(paras)
    if " ".join(rows).split() != " ".join(texts).split():
        raise ValueError("a word got lost on the way to the page")
    return pages, rows
