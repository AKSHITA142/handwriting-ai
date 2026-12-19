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
