"""The ballpoint pipeline: Eruku's own strokes turned into blue ballpoint ink, then put on notebook pages.

    eruku.png -> thinner() -> ballpoint() -> micro_repair() -> whole words -> pages

`ballpoint` (V5) and `micro_repair` (V6) are the owner's, taken over unchanged from ballpoint_v6_kaggle.ipynb.
Nothing is traced and no reading model is needed. The main pipeline (tools/my_handwriting.py) uses this ink; the
tracing pens in page.py are its backup.
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image

from ml.handwriting.lines import stack
from ml.handwriting.page import PAPER_END, ROOM, SIZE, Placed, _put, fill_rows, line_words, usual_baseline
from ml.handwriting.trace import H, PAD, S, TracedWord, line_sheet, thin, word_cuts
from ml.layout import compose

GAP = 14                    # white between two lines of eruku.png
STRENGTH, EDGE, REPAIR = .8, .65, .45
INK = (42, 44, 135)          # dark violet-blue like the owner's photo of real pen writing, bluer so it does not look black on white
LIGHT = 1                   # strength of the ink; .8 = paler
PEN = 1.9                   # normal ballpoint width in px of Eruku's 64-px lines; thicker writing is made thinner
LIMIT = 2.5                 # only writing thicker than this is slimmed; higher = slims less often
DARKEST = 255 - 30          # how far full ink pulls the red channel down in ballpoint()


# ---- the notebook ------------------------------------------------------------------------------

def ballpoint(image, strength=.8, edge=.65):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    raw = np.clip((bg - gray) / np.maximum(bg, .1), 0, 1)
    fg = raw[raw > .08]
    scale = max(.12, float(np.percentile(fg, 95))) if fg.size else 1
    a = np.clip(raw / scale, 0, 1)
    # Opposing ink evidence, including diagonals; no general dilation.
    h, w = a.shape
    p = np.pad(a, 1, mode='edge')
    support = np.maximum.reduce([np.minimum(p[y:y + h, x:x + w], p[2 - y:2 - y + h, 2 - x:2 - x + w])
                                 for y, x in [(0, 0), (0, 1), (0, 2), (1, 0)]])
    gate = np.clip((support - .25) / .45, 0, 1) * np.clip((a - .025) / .10, 0, 1)
    restored = a + strength * gate * np.maximum(support - a, 0)
    # Smooth local intensity, not geometry: constrain to observed ink.
    blur = cv2.GaussianBlur(restored, (3, 3), .65)
    core = np.clip((restored - .12) / .45, 0, 1)
    restored = restored + edge * core * np.maximum(blur - restored, 0)
    # Compress interior density variation while retaining soft edges.
    t = np.clip((restored - .035) / .68, 0, 1)
    alpha = t * t * (3 - 2 * t)
    alpha = .88 * alpha + .12 * restored
    alpha = np.where(a > .025, alpha, 0)
    rgb = np.rint(255 - (255 - np.array([30, 55, 145], np.float32)) * alpha[..., None]).astype(np.uint8)
    return rgb, a, alpha


def micro_repair(rgb, strength=0.45):
    ink = 1.0 - rgb[:, :, 0].astype(np.float32) / 255.0
    kernels = [np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], np.uint8),
               np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], np.uint8),
               np.eye(3, dtype=np.uint8),
               np.fliplr(np.eye(3, dtype=np.uint8)).copy()]
    repaired = ink.copy()
    for kernel in kernels:
        repaired = np.maximum(repaired, cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel))
    gain = np.minimum(np.maximum(repaired - ink, 0) * strength, 0.22)
    blue = np.array([28, 53, 135], dtype=np.float32)
    result = np.clip(rgb.astype(np.float32) - gain[..., None] * (255.0 - blue), 0, 255).astype(np.uint8)
    return result, gain


# ---- a thick pen in the photo -> ballpoint width ------------------------------------------------

def _middle(grey: np.ndarray, core: float = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One line 4 x as big: its ink, the line through the middle of every stroke, and half the width there.
    core: only ink darker than this counts, so the small loops a thick pen nearly filled stay open; paler
    marks are still taken whole."""
    big = cv2.resize(grey, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    mask = big < 150
    if core:
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        dark = (big < core) & mask
        share = np.bincount(lab[dark], minlength=n) / np.maximum(np.bincount(lab.ravel(), minlength=n), 1)
        mask = dark | (mask & (share < .45)[lab])
    middle = thin(mask) if mask.any() else mask
    return big, middle, cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def thinner(images: list[Image.Image], pen: float = PEN) -> list[Image.Image]:
    """Strokes thicker than a ballpoint are made thinner around their middle; the letters keep their shape.
    One factor for the whole text, so thick and thin parts stay in proportion. Thin writing comes back as it was."""
    greys = [np.array(im.convert("L")) for im in images]
    lines = [_middle(g) for g in greys]
    half = np.concatenate([d[m] for _, m, d in lines])
    if not len(half) or 2 * half.mean() / S <= LIMIT:
        return images
    if 2 * half.mean() / S > 1.6 * pen:                          # a very thick pen has nearly filled its small loops
        darkest = float(np.percentile(np.concatenate([g[g < 150] for g in greys]), 20))
        lines = [_middle(g, darkest + .18 * (255 - darkest)) for g in greys]
    full = .95 * float(np.median(np.concatenate([255 - b[m] for b, m, _ in lines])))
    k, out = pen / (2 * float(np.concatenate([d[m] for _, m, d in lines]).mean()) / S), []
    for im, (big, middle, d) in zip(images, lines):
        if not middle.any():
            out.append(im)
            continue
        away, near = cv2.distanceTransformWithLabels((~middle).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
        width, dark = np.zeros(near.max() + 1, np.float32), np.zeros(near.max() + 1, np.float32)
        width[near[middle]] = np.minimum(d[middle], np.maximum(k * d[middle], .45 * pen * S))   # thin parts stay
        dark[near[middle]] = np.maximum(255 - big[middle], full)  # a thin part must not turn pale
        ink = np.clip((width[near] - away) / S + .5, 0, 1) * dark[near]
        n, lab, st, _ = cv2.connectedComponentsWithStats((big < 200).astype(np.uint8), connectivity=8)
        dots = [c for c in range(1, n) if max(st[c, 2], st[c, 3]) <= 3 * 2 * half.mean()]
        keep = cv2.dilate(np.isin(lab, dots).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ink = np.where(keep, 255.0 - big, ink).astype(np.float32)        # full stops, commas and i-dots stay
        small = cv2.resize(ink, im.size, interpolation=cv2.INTER_AREA)
        out.append(Image.fromarray(np.clip(255 - small, 0, 255).astype(np.uint8)))
    return out


# ---- eruku.png -> pages ------------------------------------------------------------------------

def split_sheet(sheet: Image.Image, count: int) -> list[Image.Image]:
    """eruku.png -> the pictures of its lines."""
    if sheet.height != count * (H + GAP):
        raise ValueError(f"eruku.png has {sheet.height / (H + GAP):g} lines, the text needs {count}: "
                         "is it the picture of this text?")
    return [sheet.convert("L").crop((0, k * (H + GAP), sheet.width, k * (H + GAP) + H)) for k in range(count)]


def blue_sheet(images: list[Image.Image]) -> np.ndarray:
    """All of Eruku's lines at once, exactly as the notebook does it: RGB, the size of eruku.png."""
    sheet = cv2.imdecode(np.frombuffer(stack(images, GAP), np.uint8), cv2.IMREAD_COLOR)
    return micro_repair(ballpoint(sheet, STRENGTH, EDGE)[0], REPAIR)[0]


def with_page_ink(rgb: np.ndarray) -> np.ndarray:
    """The blue sheet in the ink of the page. Only the colour changes, no stroke."""
    ink = LIGHT * np.clip((255 - rgb[:, :, :1].astype(np.float32)) / DARKEST, 0, 1)
    return np.rint(255 - (255 - np.array(INK, np.float32)) * ink).astype(np.uint8)


def _whole_marks(raw: np.ndarray, clean: np.ndarray, text: str) -> np.ndarray:
    """Eruku often writes the last full stop twice. Taking one away often cuts through the other: a mark stays
    whole or goes. And of the two, the darker one stays."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((raw < 200).astype(np.uint8), connectivity=8)
    ink = np.bincount(lab.ravel(), 255.0 - raw.ravel(), n)
    kept = {c for c in range(1, n) if (clean[lab == c] < 200).any()}
    gone = [c for c in range(1, n) if c not in kept]
    if text.endswith(".") and kept and gone:
        stop = max(kept, key=lambda c: st[c, 0] + st[c, 2])
        twin = max(gone, key=lambda c: ink[c] if 0 < st[c, 0] - st[stop, 0] <= 10 else 0)
        if max(st[stop, 2], st[stop, 3]) <= 6 and 0 < st[twin, 0] - st[stop, 0] <= 10 and ink[twin] > ink[stop]:
            clean = np.where(cv2.dilate((lab == stop).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, 255, clean)
            kept = kept - {stop} | {twin}
    cut = [c for c in kept if (raw != clean)[lab == c].any()]
    whole = cv2.dilate(np.isin(lab, cut).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(whole, raw, clean).astype(np.uint8)


def _likely_cuts(line: np.ndarray, text: str) -> list[int]:
    """x between the words when the gaps cannot be told apart: where each space should be, at the palest column near."""
    ink = (255 - line.astype(int)).sum(0)
    xs = np.flatnonzero((line < 200).any(0))
    if not len(xs):
        raise ValueError(f"nothing written in: {text}")
    cuts, at, step = [0], 0, (xs[-1] - xs[0]) / len(text)
    for w in text.split()[:-1]:
        at += len(w) + 1
        x = int(xs[0] + step * (at - .5))
        a = max(cuts[-1] + 1, x - 10)
        cuts.append(a + int(np.argmin(ink[a:max(a + 1, x + 11)])))
    return [*cuts, line.shape[1]]


def _cut(rgb: np.ndarray, image: Image.Image, text: str, guess: bool = False) -> list[TracedWord]:
    """One blue line -> the ink of its words. Marks Eruku left at the ends of the line are not taken along.
    guess: a line whose words touch each other is cut where the spaces should be, not refused."""
    raw = np.full((H, image.width + 2 * PAD), 255, np.uint8)
    a = np.array(image.convert("L"))[:H]
    raw[:len(a), PAD:PAD + a.shape[1]] = a
    clean = _whole_marks(raw, line_sheet([image], [text])[:H], text)
    ink = np.zeros(raw.shape, np.float32)
    ink[:len(a), PAD:PAD + a.shape[1]] = np.clip((255 - rgb[:len(a), :a.shape[1], 0].astype(np.float32)) / DARKEST, 0, 1)
    ink[raw != clean] = 0
    try:
        cuts = word_cuts(clean, text)
    except ValueError:
        if not guess:
            raise
        cuts = _likely_cuts(clean, text)
    big = np.clip(cv2.resize(ink, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC), 0, 1)
    if not (big > .3).any():
        raise ValueError(f"nothing written in: {text}")
    return [TracedWord(w, big[:, a * S:b * S], 0, 0, 0) for w, a, b in zip(text.split(), cuts, cuts[1:])]


def _words(cut: list[TracedWord], usual: int | None) -> list[Placed]:
    """The words of one line, ready for the page. usual: the height of the other lines."""
    out, top = line_words(cut, usual), max(float(w.ink.max()) for w in cut if w.ink.size)
    for w in out:                                                # page.py lays down (232 - grey) / 172 of ink
        w.strip = np.rint(232 - 172 * LIGHT * top * (1 - w.strip / 255.0)).astype(np.uint8)
    return out


@dataclass
class Layout:
    """How one part of the text sits on the page. The default is a normal paragraph."""
    heading: bool = False       # in the middle of the line
    marker: int = 0             # 1: the first word is a bullet or number, and the next lines start after it
    space: bool = True          # an empty line before it


def flow_pages(paragraphs: list[list[Placed]], seed: int = 7, template: str | compose.Template = "ruled",
               layout: list[Layout] | None = None) -> tuple[list[Image.Image], list[str]]:
    """Word by word on to the paper, in INK. The letters are as big as the ruling asks for."""
    t = replace(compose.TEMPLATES[template] if isinstance(template, str) else template, ink=INK)
    r, rng = compose.RENDER, random.Random(seed)
    scale = SIZE / S * min(1.3, max(.7, t.rule_gap / compose.TEMPLATES["ruled"].rule_gap))
    x0 = t.margin_x + 12 if t.margin_line else t.margin_x
    width = compose.A4[0] - x0 - (t.right if t.background is not None else PAPER_END)
    room = int(width / scale / 1.02)
    ys = t.rows or range(t.top, compose.A4[1] - t.bottom + 1, t.rule_gap)
    rows: list[tuple[list[Placed], int, bool] | None] = []      # words, how far to the right, in the middle
    for p, how in zip(paragraphs, layout or [Layout()] * len(paragraphs), strict=True):
        if rows and how.space:
            rows.append(None)
        hang = p[0].strip.shape[1] + p[0].gap if how.marker and len(p) > 1 else 0
        lines = fill_rows(p[1:] if hang else p, room - hang)
        rows += [([p[0], *w] if hang and not k else w, hang if k else 0, how.heading) for k, w in enumerate(lines)]
    pages, written, n = [], [], len(ys)
    for row in rows:
        if n >= len(ys):
            pages.append(compose._blank_page(t, r))
            n = 0
            if row is None:                                      # no empty line at the top of a page
                continue
        if row is not None:
            words, right, middle = row
            parts = []
            for w in words:
                parts += [w.strip, np.full((ROOM, w.gap), 255, np.uint8)]
            strip = np.concatenate(parts[:-1], 1)
            right = max(0, (width - strip.shape[1] * scale) / 2) if middle else right * scale
            _put(pages[-1], strip, x0 + right + rng.randint(-3, 3), ys[n], scale, width - right, t, rng, r)
        written.append(" ".join(w.text for w in row[0]) if row else "")
        n += 1
    return pages, written


def blue_words(images: list[Image.Image], texts: list[str], guess: bool = False) -> tuple[list[list[Placed]], np.ndarray]:
    """Eruku's lines -> the words of every line in blue ballpoint, and the blue sheet."""
    if len(images) != len(texts):
        raise ValueError(f"{len(images)} pictures for {len(texts)} lines of text")
    images = thinner(images)
    blue, lines, y = blue_sheet(images), [], 0
    for im, t in zip(images, texts):
        lines.append(_cut(blue[y:y + im.height], im, t, guess))
        y += im.height + GAP
    usual = usual_baseline(lines)
    return [_words(line, usual) for line in lines], blue


def make_pages(images: list[Image.Image], paragraphs: list[list[str]]) -> tuple[list[Image.Image], list[str], np.ndarray]:
    """Pages, the text of every page line, and the blue sheet. No word may get lost."""
    texts = [t for p in paragraphs for t in p]
    lines, blue = blue_words(images, texts)
    paras, k = [], 0
    for p in paragraphs:
        paras.append([w for line in lines[k:k + len(p)] for w in line])
        k += len(p)
    pages, rows = flow_pages(paras)
    if " ".join(rows).split() != " ".join(texts).split():
        raise ValueError("a word got lost on the way to the page")
    return pages, rows, with_page_ink(blue)


def png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()
