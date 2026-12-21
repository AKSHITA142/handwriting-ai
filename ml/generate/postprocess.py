"""Clean-up of one generated line image.

Eruku leaves a small dot after the last word of almost every line ("sunlight..", "carbon.").
We know the text, so we count the dots the text really ends with and erase any extra dot.
Deliberately conservative: only tiny marks that sit on the baseline AND lie entirely to the
right of every other stroke are touched, and they are erased (never cropped), so a real
letter can not be cut.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _expected_trailing_dots(text: str) -> int:
    t, n = text.rstrip(), 0
    while t and t[-1] in ".,;:":
        n, t = n + 1, t[:-1]
    return min(n, 3)


def remove_trailing_specks(img: Image.Image, text: str) -> Image.Image:
    g = np.array(img.convert("L"))
    ink = (g < 200).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 2:
        return img
    proj = ink.sum(1)
    core = np.flatnonzero(proj >= 0.5 * proj.max())
    top, base = core.min(), core.max()
    xh = max(4, base - top + 1)

    def is_dot(i):
        x, y, w, h, _ = stats[i]
        return w <= 0.4 * xh and h <= 0.4 * xh and y >= top + 0.45 * xh    # small, low (on the baseline)

    # walk from the right: collect dots until the first real stroke
    order = sorted(range(1, n), key=lambda i: stats[i][0] + stats[i][2], reverse=True)
    trailing = []
    for i in order:
        if not is_dot(i):
            break
        trailing.append(i)
    if not trailing:
        return img
    first_real_right = max((stats[i][0] + stats[i][2] for i in range(1, n) if i not in trailing), default=0)
    trailing = [i for i in trailing if stats[i][0] > first_real_right]   # entirely right of all strokes
    trailing.sort(key=lambda i: stats[i][0])                             # left to right
    extra = trailing[_expected_trailing_dots(text):]
    if not extra:
        return img
    g = g.copy()
    for i in extra:                                   # erase the dot with its soft grey edge
        x, y, w, h, _ = stats[i]
        x0 = max(first_real_right + 1, x - 3)
        g[max(0, y - 3):y + h + 3, x0:x + w + 3] = 255
    return Image.fromarray(g)


# ---------------------------------------------------------------------------------------------
# Ink clean-up (stage 6). Measured on real Eruku output (tools/debug_stages.py):
# - Eruku's ink is grey, never black (darkest ~63 of 255), so lines look pale next to a pen;
#   and how dark varies from line to line.
# - some letters come out faded as a whole (an 'A' with no dark core).
# - there are 1-2 px breaks inside strokes, and pale patches inside strokes where Eruku's 8-px
#   strips meet (ink darkness rises and falls with an 8-px rhythm), which read as breaks.
# - the paper behind the words carries a very pale "ghost" texture (values 235-254).
# Each fix is small and keeps the stroke width. WHITE gaps wider than 2 px (an 'r' arm detached
# from its stem) are model mistakes: joining them here could also join two separate letters, so
# they are left for the quality check / retry to handle.
INK_TARGET = 55.0          # darkest ink after clean-up (a ball pen on paper scans at ~40-70)
PAPER_FROM = 232.0         # pixels paler than this fade to white (ghost texture); real strokes are darker
FADED_CORE = 150           # a stroke piece whose darkest pixel is paler than this = faded


# 8 stroke directions (dy, dx): horizontal, vertical, both diagonals and the steeper/shallower slants
_DIRS = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]


def _shift(a: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    """out[y, x] = a[y - dy, x - dx] (outside the image = fill)."""
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _bridge_pale(g: np.ndarray, dark: float, run: int = 2, max_gap: int = 3, passes: int = 2) -> np.ndarray:
    """Darken pale ink that lies INSIDE a stroke: a pale pixel with a stroke running through it, i.e.
    `run` dark pixels in a row on BOTH sides along one direction, within `max_gap` px.
    Eruku draws ink weaker where its 8-px strips meet, so strokes get pale patches that read as
    breaks. Stroke edges (dark on one side only) and white paper are never touched, so strokes join
    up without getting thicker (measured: +4% at most)."""
    for _ in range(passes):
        ink = g < PAPER_FROM
        is_dark = g <= dark
        best = np.full(g.shape, 255.0, np.float32)
        for dy, dx in _DIRS:
            sides = []
            for sgn in (1, -1):
                ok = np.zeros(g.shape, bool)
                val = np.full(g.shape, 255.0, np.float32)
                for j in range(1, max_gap + 1):
                    r = np.ones(g.shape, bool)
                    v = np.zeros(g.shape, np.float32)
                    for t in range(j, j + run):
                        r &= _shift(is_dark, sgn * dy * t, sgn * dx * t, False)
                        v = np.maximum(v, _shift(g, sgn * dy * t, sgn * dx * t, 255.0))
                    val = np.where(r & ~ok, v, val)
                    ok |= r
                sides.append((ok, val))
            both = sides[0][0] & sides[1][0]
            best = np.where(both, np.minimum(best, np.maximum(sides[0][1], sides[1][1])), best)
        g = np.where(ink & (best < g), best, g)          # the paler of the two stroke cores
    return g


def restore_ink(img: Image.Image) -> Image.Image:
    g = np.array(img.convert("L")).astype(np.float32)
    ink = g < PAPER_FROM
    if ink.sum() < 20:
        return img.convert("L")

    # 1. close tiny breaks (<= 2 px) inside strokes: darkest-neighbour then back (grey closing of ink);
    #    a 3x3 kernel can not fill a letter's hole or join letters a few pixels apart
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.dilate(cv2.erode(g, k), k)
    near_ink = cv2.dilate(ink.astype(np.uint8), k).astype(bool)
    # never fill a letter's hole (the eye of e, a, o): white areas enclosed by ink stay white
    n, lab, _, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    hole = (lab > 0) & ~np.isin(lab, border)
    g = np.where(near_ink & ~hole, np.minimum(g, closed), g)

    # 2. faded strokes: where even the darkest pixel nearby (about one letter wide) is pale, the stroke
    #    has no dark core -> darken it to the line's normal ink, keeping its shape (works even when
    #    only part of a letter faded)
    ink = g < PAPER_FROM
    ink_lo = float(np.percentile(g[ink], 10))
    local_min = cv2.erode(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    faded = ink & (local_min > FADED_CORE)
    if faded.any():
        n, lab, stats, _ = cv2.connectedComponentsWithStats(faded.astype(np.uint8), connectivity=8)
        lab = np.asarray(lab, dtype=np.intp)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 8               # not single pale specks
        m = keep[lab] & faded
        lm = local_min[m]
        g[m] = ink_lo + (g[m] - lm) * (PAPER_FROM - ink_lo) / np.maximum(PAPER_FROM - lm, 1.0)

    # 2b. pale patches inside strokes (Eruku's strip seams) -> as dark as the stroke around them
    g = _bridge_pale(g, dark=float(np.percentile(g[g < PAPER_FROM], 40)))

    # 3. one darkness for every line: the line's strong ink goes to INK_TARGET, paper stays white;
    #    the in-between edge pixels keep their soft ramp, so strokes do not get thicker
    lo = float(np.percentile(g[g < PAPER_FROM], 10))
    if lo > INK_TARGET:
        g = np.where(g < PAPER_FROM, INK_TARGET + (g - lo) * (PAPER_FROM - INK_TARGET) / (PAPER_FROM - lo), g)
        g = np.maximum(g, INK_TARGET * 0.6)          # what was darker than the 10% level stays darkest

    # 4. ghost texture: the palest pixels fade smoothly to white
    fade = np.clip((g - PAPER_FROM) / (250.0 - PAPER_FROM), 0, 1)
    g = np.where(g >= PAPER_FROM, g + fade * (255 - g), g)
    return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))


def pieces_per_letter(img: Image.Image, text: str) -> float:
    """How broken a line is: separate ink pieces per letter (after restore_ink).
    A writer's own lines give their normal level (print writing ~1, joined writing < 1: dots and
    crossbars add pieces, joins remove them); a clearly higher value means strokes broke apart."""
    g = np.array(img.convert("L"))
    n, _, stats, _ = cv2.connectedComponentsWithStats((g < 160).astype(np.uint8), connectivity=8)
    pieces = int((stats[1:, cv2.CC_STAT_AREA] >= 3).sum()) if n > 1 else 0
    letters = sum(ch.isalnum() for ch in text)
    return pieces / max(letters, 1)
