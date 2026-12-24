"""What Eruku is asked to write and to copy, and small repairs of what comes back."""
from __future__ import annotations

import io
import re
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 42                  # characters Eruku writes well in one line
SHORT = 15                  # it writes shorter lines fat and blurred
SAMPLE_TEXT = ["The quick brown fox jumps over a lazy dog", "Pack my box with 5 dozen jugs, please."]


def text_lines(text: str) -> list[list[str]]:
    """Paragraphs -> lines for Eruku. The page decides later where its own lines end."""
    out = []
    for p in text.split("\n"):
        if not p.strip():
            continue

        def wrap(width):
            return textwrap.wrap(p, width, break_long_words=False, break_on_hyphens=False)

        lines = wrap(WIDTH)
        for width in range(WIDTH - 1, 20, -1):
            if len(lines[-1]) >= SHORT or len(lines) == 1:
                break
            if len(wrap(width)) == len(lines) and len(wrap(width)[-1]) > len(lines[-1]):
                lines = wrap(width)
        out.append(lines)
    return out


def pairs_to_try(lines: list[Image.Image], most: int = 4) -> list[tuple[int, ...]]:
    """Two long lines together work best. First neighbours that share no line, then others."""
    longest = max(im.width / im.height * min(im.height, 1.5 * float(np.median([i.height for i in lines])))
                  for im in lines)
    good = [i for i, im in enumerate(lines) if im.width >= .6 * longest] or [0]
    if len(good) == 1:
        return [(good[0],)]
    apart = [(good[k], good[k + 1]) for k in range(len(good) - 2, -1, -2)]
    rest = [(good[k], good[k + 1]) for k in range(len(good) - 3, -1, -2)]
    rest += [(good[k], good[k + 2]) for k in range(len(good) - 3, -1, -1)]
    return (apart + rest)[:most]


def drop_specks(line: Image.Image, text: str) -> Image.Image:
    """Eruku often leaves a tiny mark left of the first word, and one after the last."""
    g = np.array(line.convert("L"))
    n, lab, st, _ = cv2.connectedComponentsWithStats((g < 235).astype(np.uint8), connectivity=8)
    big = [c for c in range(1, n) if st[c, 4] >= 25]
    if not big:
        return line
    left = min(st[c, 0] for c in big)
    right = max(st[c, 0] + st[c, 2] for c in big)
    for c in range(1, n):
        before = st[c, 0] + st[c, 2] <= left - 8 and not text[0] in "\"'"
        after = st[c, 0] >= right and text[-1].isalnum()
        if st[c, 4] < 25 and (before or after):
            g[lab == c] = 255
    return Image.fromarray(g)


def sample_sheet(samples: list[list[Image.Image]], names: list[str]) -> Image.Image:
    """The samples under each other, with their names, for the writer to choose from."""
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    except OSError:
        font = ImageFont.load_default(30)
    rows = [im for s in samples for im in s]
    row, head = max(im.height for im in rows) + 14, 44
    out = Image.new("RGB", (max(im.width for im in rows) + 40, sum(head + row * len(s) + 20 for s in samples)), "white")
    d, y = ImageDraw.Draw(out), 0
    for name, s in zip(names, samples):
        d.text((12, y + 6), name, fill=(200, 30, 30), font=font)
        y += head
        for im in s:
            out.paste(im.convert("RGB"), (20, y))
            y += row
        y += 20
    return out


def join_lines(imgs: list[Image.Image], gap: float = 24.0) -> Image.Image:
    """Several lines side by side as one longer reference (more letters to copy from).
    gap = the white between them at 64 px line height; Eruku writes best from about 24."""
    h = 128
    parts = [im.convert("L").resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS) for im in imgs]
    out = Image.new("L", (sum(p.width for p in parts) + round(gap * h / 64) * (len(parts) - 1), h), 255)
    x = 0
    for p in parts:
        out.paste(p, (x, 0))
        x += p.width + round(gap * h / 64)
    return out


def tidy(read: str) -> str:
    """What the reading model read, without the spaces it puts before a comma or full stop."""
    return re.sub(r"\s+([.,;:!?)])", r"\1", read) or "?"


def case(lines: list[Image.Image], says: list[str], pair) -> tuple[Image.Image, str]:
    """The lines of the photo Eruku copies, as one picture, and what they say."""
    given = join_lines([lines[i] for i in pair]).convert("RGB") if len(pair) > 1 else lines[pair[0]]
    return given, " ".join(says[i] for i in pair)


def stack(imgs: list[Image.Image], gap: int = 14) -> bytes:
    """The lines under each other as one PNG (eruku.png)."""
    out = Image.new("L", (max(i.width for i in imgs), sum(i.height + gap for i in imgs)), 255)
    y = 0
    for im in imgs:
        out.paste(im.convert("L"), (0, y))
        y += im.height + gap
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()
