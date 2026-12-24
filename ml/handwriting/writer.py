"""Eruku writes the lines, for the terminal command (tools/my_handwriting.py) and the website (server/worker.py)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image

from ml.handwriting.lines import drop_specks
from ml.handwriting.trace import word_cuts

BATCH = 6                   # lines written at the same time
TRIES = 3                   # a failed line is written again at most this often
WHOLE_REFERENCE = 10_000    # both lines of the photo side by side, not shortened


def failed(line, text: str) -> bool:
    """Eruku did not finish the line, or fewer words can be seen than it should have."""
    if not line.stopped:
        return True
    try:
        word_cuts(np.array(drop_specks(line.image, text).convert("L"))[:64], text)
    except ValueError:
        return True
    return False


def halves(text: str) -> list[str]:
    words = text.split()
    k = len(words) // 2
    return [" ".join(words[:k]), " ".join(words[k:])] if k else [text]


def side_by_side(parts: list, gap: int = 34):
    """Parts of one line -> the line, with a normal space between the words."""
    if len(parts) == 1:
        return parts[0]
    cut = []
    for o in parts:
        g = np.array(o.image.convert("L"))
        xs = np.flatnonzero((g < 200).any(0))
        cut.append(g[:, xs[0]:xs[-1] + 1] if len(xs) else g)
    h = max(g.shape[0] for g in cut)
    cut = [np.pad(g, ((0, h - g.shape[0]), (gap, 0)), constant_values=255) for g in cut]
    parts[0].image, parts[0].stopped = Image.fromarray(np.concatenate(cut, 1)), all(o.stopped for o in parts)
    return parts[0]


def write(fe, given: Image.Image, says: str, texts: list[str], seed: int = 0,
          progress: Callable[[int, int], None] | None = None, log=print) -> list[Image.Image]:
    """Eruku's picture of every text, in the writing of `given` (a picture that says `says`).
    progress(written, total) after every batch; the total grows when lines are written again."""
    import torch

    count, total = 0, len(texts)

    def batches(style, todo):
        nonlocal count
        out = []
        for k in range(0, len(todo), BATCH):
            out += fe.generate(style, todo[k:k + BATCH], style_text=says)
            count += len(todo[k:k + BATCH])
            if progress:
                progress(count, total)
        return out

    torch.manual_seed(seed)
    done = batches(fe.style_latents(given, max_width=WHOLE_REFERENCE), texts)
    for again in range(1, TRIES + 1):                     # a line that ran away or broke off is written again
        bad = [i for i, o in enumerate(done) if failed(o, texts[i])]
        if not bad:
            break
        log(f"written again: {[texts[i] for i in bad]}")
        torch.manual_seed(seed + 1000 * again)
        style = fe.style_latents(given, max_width=WHOLE_REFERENCE)       # a fresh look at the same sample; the old one fails again
        parts = [halves(texts[i]) if again == TRIES else [texts[i]] for i in bad]        # last try: in two halves
        flat = [t for p in parts for t in p]
        total += len(flat)
        new = batches(style, flat)
        for i, p in zip(bad, parts):
            done[i] = side_by_side(new[:len(p)])
            new = new[len(p):]
    return [o.image for o in done]
