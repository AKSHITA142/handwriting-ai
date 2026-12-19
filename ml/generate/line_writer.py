"""Write many lines in the user's handwriting: reference choice, batching, quality check, retry.

Per page, pick a few references (best quality + most shared letters with the page text) and
rotate them line by line: consecutive lines never use the same reference (natural variation),
and lines sharing a reference run in one batch on the GPU (speed).
Every line is read back by TrOCR; a line that did not stop on its own or reads badly is retried
with a different reference, keeping the best attempt.
"""
from __future__ import annotations

import time
from typing import Callable

from PIL import Image

from ml.core.interfaces import GeneratedLine
from ml.core.types import StyleLine, StyleProfile
from ml.generate.eruku_fast import FastEruku
from ml.generate.postprocess import remove_trailing_specks

ReadFn = Callable[[Image.Image], str]


def cer(pred: str, target: str) -> float:
    a, b = " ".join(pred.split()), " ".join(target.split())
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return round(prev[-1] / max(1, len(b)), 3)


def choose_page_references(profile: StyleProfile, texts: list[str], k: int = 3) -> list[StyleLine]:
    want = set("".join(texts)) - {" "}

    def score(l: StyleLine) -> float:
        return l.quality_score + 0.6 * len(want & set(l.transcription)) / max(1, len(want))

    return sorted(profile.reference_lines, key=score, reverse=True)[:max(1, k)]


def write_lines(fe: FastEruku, profile: StyleProfile, texts: list[str], read_fn: ReadFn | None = None,
                k_refs: int = 3, max_batch: int = 12, max_cer: float = 0.25, attempts: int = 2,
                log: Callable[[str], None] = print,
                progress: Callable[[int, int], None] | None = None) -> list[GeneratedLine]:
    """progress(done, total) is called after every batch (total grows if lines are retried)."""
    refs = choose_page_references(profile, texts, k_refs)
    styles: dict[str, object] = {}

    def style_of(ref: StyleLine):
        if ref.id not in styles:
            styles[ref.id] = fe.style_latents(Image.open(ref.image_path))
        return styles[ref.id]

    best: dict[int, GeneratedLine] = {}
    tries: dict[int, int] = {}
    todo = {i: i % len(refs) for i in range(len(texts)) if texts[i].strip()}   # line -> ref index
    done_n, total_n = 0, len(todo)
    for attempt in range(1, attempts + 1):
        if not todo:
            break
        by_ref: dict[int, list[int]] = {}
        for i, r in todo.items():
            by_ref.setdefault(r, []).append(i)
        t0, retry = time.time(), {}
        for r, idxs in by_ref.items():
            for s in range(0, len(idxs), max_batch):
                chunk = idxs[s:s + max_batch]
                outs = fe.generate(style_of(refs[r]), [texts[i] for i in chunk])
                for i, raw in zip(chunk, outs):
                    tries[i] = attempt
                    raw.image = remove_trailing_specks(raw.image, texts[i])      # Eruku's extra end dot
                    read = read_fn(raw.image) if read_fn else ""
                    score = cer(read, texts[i]) if read_fn else 0.0
                    if not raw.stopped:
                        score = max(score, 1.0)                          # runaway: always retry
                    g = GeneratedLine(image=raw.image, text=texts[i], reference_id=refs[r].id,
                                      cer=score, attempts=attempt)
                    if i not in best or g.cer < best[i].cer:
                        best[i] = g
                    if score > max_cer and len(refs) > 1:
                        retry[i] = (r + 1) % len(refs)
                done_n += len(chunk)
                if progress:
                    progress(done_n, max(total_n, done_n))
        log(f"attempt {attempt}: {len(todo)} lines in {time.time() - t0:.1f}s, "
            f"{len(retry)} to retry")
        todo = retry
        total_n += len(retry)
    for i, g in best.items():
        g.attempts = tries[i]                                            # attempts made, not the winning one
    return [best.get(i) for i in range(len(texts))]
