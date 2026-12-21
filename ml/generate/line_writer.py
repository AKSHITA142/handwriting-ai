"""Write many lines in the user's handwriting: reference choice, batching, quality check, retry.

Per page, pick a few references (best quality + most shared letters with the page text) and
rotate them line by line: consecutive lines never use the same reference (natural variation),
and lines sharing a reference run in one batch on the GPU (speed).
Every line is read back by TrOCR; a line that did not stop on its own or reads badly is retried
with a different reference, keeping the best attempt.

Broken strokes (GPU test, 18 real lines, tools/gpu_ink_test.py):
- the reference line matters most: from one of the writer's lines Eruku wrote 0.79 ink pieces per
  letter, from another 0.93 (the writer's own pages: 0.82). rank_references() measures this once per
  profile, and choose_page_references() prefers the lines Eruku writes best from.
- trying again with fresh randomness and keeping the least broken line was better in 9/18 lines and
  never worse, so a line clearly more broken than the writer's own lines is retried that way.
"""
from __future__ import annotations

import statistics
import time
from typing import Any, Callable

from PIL import Image

from ml.core.interfaces import GeneratedLine
from ml.core.types import StyleLine, StyleProfile
from ml.generate.eruku_fast import FastEruku
from ml.generate.postprocess import pieces_per_letter, remove_trailing_specks, restore_ink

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


PROBE_TEXTS = ["The quick brown fox jumps over the lazy dog", "Writing every letter clearly matters"]
RANK_TOP = 6               # references tested by rank_references (~4 s of GPU each, incl. 2 read-backs)
READ_WEIGHT = 4.0          # a wrong letter matters more than a broken stroke (GPU test: ranking on
                           # breaks alone picked a line whose t reads as l: "Arlificial", "mosl")
BREAK_MARGIN = 1.15        # retry a line with > 15% more ink pieces per letter than the writer's own lines


def own_pieces_per_letter(profile: StyleProfile) -> float | None:
    """How joined-up the writer's own reference lines are (median ink pieces per letter)."""
    vals = [pieces_per_letter(Image.open(l.image_path), l.transcription)
            for l in profile.reference_lines if sum(c.isalnum() for c in l.transcription) >= 8]
    return round(statistics.median(vals), 3) if vals else None


def rank_references(fe: FastEruku, profile: StyleProfile, read_fn: ReadFn | None = None,
                    top: int = RANK_TOP, log: Callable[[str], None] = print) -> None:
    """Write two test sentences from each of the best `top` references and store how well it went
    (StyleLine.gen_score: broken pieces per letter + READ_WEIGHT x read-back error + 1 if it never
    stopped). Uses the style without randomness so the ranking is repeatable. Fills the profile
    in place."""
    t0 = time.time()
    for ref in profile.reference_lines[:top]:
        outs = fe.generate(fe.style_latents(Image.open(ref.image_path), sample=False), PROBE_TEXTS)
        total = 0.0
        for raw, text in zip(outs, PROBE_TEXTS):
            img = restore_ink(remove_trailing_specks(raw.image, text))
            total += pieces_per_letter(img, text) + (1.0 if not raw.stopped else 0.0)
            if read_fn:
                total += READ_WEIGHT * cer(read_fn(img), text)
        ref.gen_score = round(total / len(PROBE_TEXTS), 3)
    profile.own_pieces_per_letter = own_pieces_per_letter(profile)
    ranked = sorted((l for l in profile.reference_lines if l.gen_score is not None), key=lambda l: l.gen_score or 0)
    log(f"ranked {len(ranked)} references in {time.time() - t0:.1f}s: "
        + ", ".join(f"{l.id} {l.gen_score}" for l in ranked[:5]))


def choose_page_references(profile: StyleProfile, texts: list[str], k: int = 3) -> list[StyleLine]:
    """Quality + shared letters; once rank_references() has run, only tested lines are used and the
    ones Eruku writes most continuously from count most (a 0.14 gen_score gap outweighs letter overlap)."""
    want = set("".join(texts)) - {" "}
    pool = [l for l in profile.reference_lines if l.gen_score is not None] or profile.reference_lines

    def score(l: StyleLine) -> float:
        s = l.quality_score + 0.6 * len(want & set(l.transcription)) / max(1, len(want))
        return s - 3.0 * l.gen_score if l.gen_score is not None else s

    return sorted(pool, key=score, reverse=True)[:max(1, k)]


def write_lines(fe: FastEruku, profile: StyleProfile, texts: list[str], read_fn: ReadFn | None = None,
                k_refs: int = 3, max_batch: int = 12, max_cer: float = 0.25, attempts: int = 3,
                log: Callable[[str], None] = print,
                progress: Callable[[int, int], None] | None = None) -> list[GeneratedLine | None]:
    """progress(done, total) is called after every batch (total grows if lines are retried).
    Empty lines (paragraph gaps) come back as None.

    A line is retried (up to `attempts` tries in all; the best try is kept) when it
    - reads badly (read-back error > max_cer) or never stopped  -> next reference
    - is clearly more broken than the writer's own lines          -> same reference, fresh randomness
    """
    refs = choose_page_references(profile, texts, k_refs)
    own = profile.own_pieces_per_letter
    break_limit = own * BREAK_MARGIN if own else None
    styles: dict[str, Any] = {}

    def style_of(ref: StyleLine, fresh: bool = False) -> Any:
        if fresh:                                    # a new random draw of the same style
            return fe.style_latents(Image.open(ref.image_path))
        if ref.id not in styles:
            styles[ref.id] = fe.style_latents(Image.open(ref.image_path))
        return styles[ref.id]

    def badness(read_err: float, breaks: float) -> float:
        """One number to keep the best try: wrong letters count most, then broken strokes
        (a try with 2 more wrong letters in 45 never wins just for being less broken)."""
        return READ_WEIGHT * read_err + (0.5 * max(0.0, breaks - own) if own else 0.0)

    best: dict[int, tuple[float, GeneratedLine]] = {}
    tries: dict[int, int] = {}
    todo = {i: (i % len(refs), False) for i in range(len(texts)) if texts[i].strip()}   # line -> (ref, fresh)
    done_n, total_n = 0, len(todo)
    for attempt in range(1, attempts + 1):
        if not todo:
            break
        groups: dict[tuple[int, bool], list[int]] = {}
        for i, key in todo.items():
            groups.setdefault(key, []).append(i)
        t0, retry, n_broken = time.time(), {}, 0
        for (r, fresh), idxs in groups.items():
            for s in range(0, len(idxs), max_batch):
                chunk = idxs[s:s + max_batch]
                outs = fe.generate(style_of(refs[r], fresh), [texts[i] for i in chunk])
                for i, raw in zip(chunk, outs):
                    tries[i] = attempt
                    raw.image = remove_trailing_specks(raw.image, texts[i])      # Eruku's extra end dot
                    raw.image = restore_ink(raw.image)                             # tiny breaks, faded strokes, darkness
                    read = read_fn(raw.image) if read_fn else ""
                    score = cer(read, texts[i]) if read_fn else 0.0
                    if not raw.stopped:
                        score = max(score, 1.0)                          # runaway: always retry
                    breaks = pieces_per_letter(raw.image, texts[i])
                    g = GeneratedLine(image=raw.image, text=texts[i], reference_id=refs[r].id,
                                      cer=score, attempts=attempt)
                    b = badness(score, breaks)
                    if i not in best or b < best[i][0]:
                        best[i] = (b, g)
                    if score > max_cer and len(refs) > 1:
                        retry[i] = ((r + 1) % len(refs), False)
                    elif break_limit and breaks > break_limit and sum(c.isalnum() for c in texts[i]) >= 4:
                        retry[i] = (r, True)                             # same good style, new draw
                        n_broken += 1
                done_n += len(chunk)
                if progress:
                    progress(done_n, max(total_n, done_n))
        log(f"attempt {attempt}: {len(todo)} lines in {time.time() - t0:.1f}s, "
            f"{len(retry)} to retry ({n_broken} for broken strokes)")
        todo = retry if attempt < attempts else {}
        total_n += len(todo)
    out: dict[int, GeneratedLine] = {}
    for i, (_, g) in best.items():
        g.attempts = tries[i]                                            # attempts made, not the winning one
        out[i] = g
    return [out.get(i) for i in range(len(texts))]
