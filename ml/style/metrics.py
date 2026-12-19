"""Measurements of a writer's handwriting, used by the page layout (Day 3) and reference choice.

All *_px values are at Eruku's scale: a line image 64 px tall. Layout scales them to the page.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

ERUKU_H = 64


def to_height64(img: Image.Image) -> Image.Image:
    w, h = img.size
    return img.convert("RGB").resize((max(8, round(w * ERUKU_H / h)), ERUKU_H), Image.LANCZOS)


def _slant_deg(ink: np.ndarray) -> float:
    """Shear angle that makes strokes most vertical (+ = leans right)."""
    h, w = ink.shape
    src = ink.astype(np.uint8) * 255
    best, best_a = -1.0, 0.0
    for a in range(-30, 31, 2):
        t = np.tan(np.radians(a))
        m = np.float32([[1, t, -t * h], [0, 1, 0]])      # x' = x + t*(y - h): straightens a right lean
        sheared = cv2.warpAffine(src, m, (w + int(abs(t) * h) + 2, h))
        proj = sheared.sum(0).astype(np.float64)
        score = float((proj ** 2).sum())
        if score > best:
            best, best_a = score, float(a)
    return best_a


def line_metrics(line: Image.Image, text: str = "") -> dict:
    """x-height, slant, word gap, character width, ink darkness of one line (at 64 px height)."""
    img = to_height64(line)
    g = np.array(img.convert("L"))
    ink = g < 160
    proj = ink.sum(1)
    core = np.flatnonzero(proj >= 0.5 * proj.max()) if proj.max() else np.array([0])
    x_height = float(core.max() - core.min() + 1)

    cols = ink.any(0)
    xs = np.flatnonzero(cols)
    gaps = []
    if len(xs) > 1:
        d = np.diff(xs) - 1
        gaps = d[d >= max(4, 0.35 * x_height)]           # gaps wider than a letter gap = word gaps
    word_gap = float(np.median(gaps)) if len(gaps) else 0.0
    ink_width = float(xs[-1] - xs[0] + 1) if len(xs) else 0.0
    n_chars = len(text.strip()) if text else 0
    return {
        "x_height_px": x_height,
        "slant_deg": _slant_deg(ink),
        "word_gap_px": word_gap,
        "char_width_px": ink_width / n_chars if n_chars else 0.0,
        "darkness": float(1 - np.median(g[ink]) / 255) if ink.any() else 0.0,
        "width64": img.width,
    }


def page_metrics(boxes: list[dict], page_width: int) -> dict:
    """Line spacing (in x-heights) and left margin (fraction of page width) from one page."""
    out = {"line_spacing_xh": None, "margin_left_frac": None}
    if not boxes:
        return out
    cores = [b["core"] for b in boxes]
    xh = np.median([c[1] - c[0] for c in cores])
    centres = sorted((c[0] + c[1]) / 2 for c in cores)
    steps = np.diff(centres)
    if len(steps):
        typical = np.median(steps)
        steps = steps[steps < 1.6 * typical]              # ignore skipped lines / paragraph gaps
        if len(steps):
            out["line_spacing_xh"] = float(np.median(steps) / max(xh, 1))
    starts = [b["x0"] / page_width for b in boxes if b["x0"] < 0.4 * page_width]
    if starts:
        out["margin_left_frac"] = float(np.percentile(starts, 20))
    return out
