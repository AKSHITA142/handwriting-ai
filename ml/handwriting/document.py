"""A whole text, with headings and bullet points, in someone's writing on any notebook page (used by the website).

What is a heading or a bullet point is decided by the same rules as before (ml/layout/planner.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ml.handwriting.ballpoint import LIGHT, PEN, Layout, blue_words, flow_pages
from ml.handwriting.lines import SHORT, text_lines
from ml.handwriting.page import BASE, ROOM, Placed
from ml.handwriting.trace import S
from ml.layout.compose import Template
from ml.layout.planner import BULLET, _is_heading


@dataclass
class Part:
    words: list[str]            # what Eruku writes
    how: Layout
    dash: bool = False          # a "-" bullet: drawn here, Eruku cannot write a lone dash


def parts_of(text: str) -> list[Part]:
    """Empty line = new paragraph. A single new line starts a new line on the page too."""
    out: list[Part] = []
    text = text.replace("\r\n", "\n").replace("\t", " ")
    for par in (p.strip() for p in re.split(r"\n\s*\n", text)):
        whole, space = "\n" not in par and bool(par) and _is_heading(par), True
        for line in par.split("\n"):
            heading = whole or line.lstrip().startswith("#")
            line = line.strip().lstrip("#").strip() if heading else line
            m = None if heading else BULLET.match(line)
            dash = bool(m) and m.group(0).strip() in "-*\u2022"
            words = (line[m.end():] if dash else line).split()
            if words and words != ["-"]:
                out.append(Part(words, Layout(heading, int(bool(m)), space), dash))
                space = False
    return out


def eruku_lines(parts: list[Part]) -> list[str]:
    """The lines Eruku writes. It writes short lines badly, so a short heading or bullet point shares a line with
    what comes after it. The page puts every word back where it belongs."""
    groups, carry = [], ""
    for p in parts:
        carry = f"{carry} {' '.join(p.words)}".strip()
        if len(carry) >= SHORT:
            groups.append(carry)
            carry = ""
    if carry:
        groups = [*groups[:-1], f"{groups[-1]} {carry}"] if groups else [carry]
    return [t for g in groups for lines in text_lines(g) for t in lines]


def _dash() -> Placed:
    strip = np.full((ROOM, 15 * S), 255, np.uint8)
    y = BASE - 8 * S
    cv2.line(strip, (2 * S, y + 3), (13 * S, y - 3), int(232 - 172 * LIGHT), round(PEN * S), cv2.LINE_AA)
    return Placed("-", strip, 18 * S)


def make_document(images: list[Image.Image], parts: list[Part], template: str | Template = "ruled",
                  seed: int = 7) -> tuple[list[Image.Image], list[str]]:
    """Eruku's pictures of eruku_lines(parts) -> pages, and the text of every page line. No word may get lost."""
    lines, _ = blue_words(images, eruku_lines(parts), guess=True)
    words = [w for line in lines for w in line]
    if [w.text for w in words] != [w for p in parts for w in p.words]:
        raise ValueError("Some words could not be written. Please try again.")
    placed, k = [], 0
    for p in parts:
        placed.append([_dash()] * p.dash + words[k:k + len(p.words)])
        k += len(p.words)
    return flow_pages(placed, seed, template, [p.how for p in parts])
