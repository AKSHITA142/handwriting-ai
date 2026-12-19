"""Tidy one extracted line and decide whether Eruku can safely use it as a style reference.

Day 1 showed every runaway / garbage generation came from a bad reference:
a ruled-line tail after the last word, a huge blank gap, or a dash at the end.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _col_extent(ink: np.ndarray) -> np.ndarray:
    """Vertical ink extent per column (-1 = empty column)."""
    any_ = ink.any(0)
    top = np.argmax(ink, 0)
    bot = ink.shape[0] - 1 - np.argmax(ink[::-1], 0)
    return np.where(any_, bot - top, -1)


def check_reference(line: Image.Image, text: str = "") -> tuple[Image.Image, dict]:
    """Returns (tidied line, {"verdict": good|weak|skip, "why": str, "width64": int}).

    - cuts ruled-line tails / dashes stuck to either end (even when joined to a 'y' descender)
    - squeezes very wide blank gaps (Eruku copies them, then writes nothing)
    - skips lines that still contain a long flat stroke (underline / ruling)
    - marks very short lines as weak (too few letters to learn the style from)
    `text` is optional; it only refines the "too short" test.
    """
    g = np.array(line.convert("L"))
    h = g.shape[0]
    ink = g < 200                                  # catches faint, grey ruling too
    ext = _col_extent(ink)
    thick = np.flatnonzero(ext > 0.12 * h)         # columns that contain real letter strokes
    if len(thick):
        x0, x1 = thick[0], thick[-1] + 1
        # beyond the outermost letter column there are only thin strokes:
        # keep short ones (full stop, comma), cut long ones (ruled line, dash, margin stub)
        if (ext[x1:] >= 0).sum() > 0.6 * h:
            g, ink = g[:, :x1 + 6], ink[:, :x1 + 6]
        if (ext[:x0] >= 0).sum() > 0.6 * h:
            g, ink = g[:, max(0, x0 - 6):], ink[:, max(0, x0 - 6):]

    # drop flat specks sitting alone at either end
    xs = np.flatnonzero(ink.any(0))
    if len(xs):
        pieces = np.split(xs, np.flatnonzero(np.diff(xs) > 0.3 * h) + 1)

        def flat(p):
            ys = np.flatnonzero(ink[:, p[0]:p[-1] + 1].any(1))
            return ys[-1] - ys[0] <= 0.2 * h

        while len(pieces) > 1 and flat(pieces[-1]):
            pieces.pop()
        while len(pieces) > 1 and flat(pieces[0]):
            pieces.pop(0)
        a0, a1 = max(0, pieces[0][0] - 8), pieces[-1][-1] + 9
        g, ink = g[:, a0:a1], ink[:, a0:a1]

    # squeeze blank gaps wider than 0.6 x line height
    keep, run = [], 0
    for x, c in enumerate(ink.any(0)):
        run = 0 if c else run + 1
        if c or run <= int(0.6 * h):
            keep.append(x)
    g, ink = g[:, keep], ink[:, keep]
    out = Image.fromarray(g).convert("RGB")

    # longest run of thin-only columns left inside the line (small gaps tolerated)
    ext = _col_extent(ink)
    longest = run = gap = 0
    for e in ext:
        if 0 <= e <= 0.12 * h:
            run, gap = run + 1 + gap, 0
        elif e < 0 and run and gap < 6:
            gap += 1
        else:
            run, gap = 0, 0
        longest = max(longest, run)

    width64 = int(g.shape[1] * 64 / h)
    letters = sum(ch.isalnum() for ch in text) if text else 99
    why = []
    if longest > 1.5 * h:
        why.append("long flat stroke (ruled line / underline)")
    if letters < 8 or width64 < 300:
        why.append("too short")
    verdict = "skip" if any("flat" in w for w in why) else ("weak" if why else "good")
    return out, {"verdict": verdict, "why": ", ".join(why), "width64": width64}
