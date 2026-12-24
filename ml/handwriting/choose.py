"""Which of the samples is the best one to write with, decided without a person.

Every sample is the same known text (lines.SAMPLE_TEXT), so three things can be measured:
    how sure the reading model is of each word, how many words it reads wrongly, how many letters are broken.
The person may still choose another one: this is the recommendation, and what is used if nobody answers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ml.handwriting.lines import SAMPLE_TEXT
from ml.handwriting.trace import H, line_sheet, word_cuts

WORST = 8.0                 # surprise of a word nobody can read; more makes no difference
WRONG, BROKEN = 2.0, .3     # what a share of wrong words, and one break per word, weigh against surprise
INK = 185                   # darker than this = ink


@dataclass
class Score:
    unsure: float           # mean surprise of the words, 0 = certain
    wrong: float            # share of the words read as something else
    broken: float           # pieces of ink per word more than it has letters and dots

    @property
    def total(self) -> float:
        """Lower is better."""
        return self.unsure + WRONG * self.wrong + BROKEN * self.broken


def _plain(text: str) -> list[str]:
    return [w for w in (re.sub(r"[^a-z0-9]", "", w) for w in text.lower().split()) if w]


def _pieces(word: np.ndarray) -> int:
    n, _, st, _ = cv2.connectedComponentsWithStats((word < INK).astype(np.uint8), connectivity=8)
    return int((st[1:, 4] >= 3).sum())


def score(images: list[Image.Image], reader, texts: list[str] = SAMPLE_TEXT) -> Score:
    """images = Eruku's pictures of texts. A line in which words are missing counts as unreadable."""
    crops, words, lost, wrong, broken = [], [], 0, 0, []
    for im, text in zip(images, texts):
        seen = _plain(reader.read(im.convert("RGB")))
        for w in _plain(text):
            if w in seen:
                seen.remove(w)
            else:
                wrong += 1
        line = line_sheet([im], [text])[:H]
        try:
            cuts = word_cuts(line, text)
        except ValueError:
            lost += len(text.split())
            continue
        for a, b, w in zip(cuts, cuts[1:], text.split()):
            word = line[:, a:b]
            xs = np.flatnonzero((word < INK).any(0))
            if not len(xs):
                lost += 1
                continue
            crops.append(Image.fromarray(word[:, max(0, xs[0] - 6):xs[-1] + 7]).convert("RGB"))
            words.append(w)
            broken.append(max(0, _pieces(word) - len(w) - w.count("i") - w.count("j")))
    unsure = list(np.minimum(reader.surprise(crops, words), WORST)) if crops else []
    return Score(float(np.mean(unsure + [WORST] * lost)), wrong / sum(len(_plain(t)) for t in texts),
                 float(np.mean(broken)) if broken else 0.0)


def best(samples: list[list[Image.Image]], reader) -> tuple[int, list[Score]]:
    """Number of the best sample, and the score of every one."""
    scores = [score(s, reader) for s in samples]
    return int(np.argmin([s.total for s in scores])), scores


def written(lines: list[Image.Image], says: list[str]) -> list[int]:
    """Numbers of the lines that really are writing. In a pattern, a stain or the edge of the table, the
    reading model finds far fewer letters for the width than in the other lines."""
    dense = [len(s.replace(" ", "")) * im.height / im.width for im, s in zip(lines, says)]
    usual = float(np.median(dense)) if dense else 0.0
    return [i for i, d in enumerate(dense) if d >= .5 * usual] or list(range(len(lines)))
