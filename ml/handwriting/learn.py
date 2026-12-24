"""Photos of someone's writing -> up to four samples of what Eruku can do with it, and the recommended one.

Kept in one folder: hand.json, refs/A.png (the lines of the photo Eruku copies) and samples/A.png (the sample in blue ink).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from PIL import Image

from ml.handwriting import ballpoint, choose
from ml.handwriting.lines import SAMPLE_TEXT, case, pairs_to_try, tidy
from ml.handwriting.photo import written_lines
from ml.handwriting.read_page import better_words
from ml.handwriting.writer import write

SAMPLES = 4
MIN_LINES = 2


def cases_of(pages: list[tuple[list[Image.Image], list[str]]]) -> list[tuple[Image.Image, str]]:
    """What Eruku should copy: two lines of one page each time, taking turns between the pages."""
    each = []
    for lines, says in pages:
        real = choose.written(lines, says) if lines else []
        pairs = pairs_to_try([lines[i] for i in real], SAMPLES) if real else []
        each.append([case(lines, says, [real[i] for i in p]) for p in pairs])
    turns = [c[k] for k in range(SAMPLES) for c in each if k < len(c)]
    return turns[:SAMPLES]


def learn(photos: list[Image.Image], fe, reader, folder: Path, progress: Callable[[float, str], None],
          log=print, read_pages: Callable[[], list[list[str]]] | None = None) -> dict:
    """read_pages: gives what Qwen3-VL read, the lines of every photo. Without it, or if it fails: TrOCR's words.
    ValueError, in words for the user, if the photos cannot be used."""
    pages, blue = [], True
    for n, photo in enumerate(photos):
        progress(.05 + .35 * n / len(photos), f"Reading page {n + 1} of {len(photos)}")
        lines, pen = written_lines(photo)
        blue = blue and pen
        pages.append((lines, [tidy(reader.read(im)) for im in lines]))
    found = sum(len(lines) for lines, _ in pages)
    log(f"{found} lines: {[s for _, says in pages for s in says]}")
    if found < MIN_LINES:
        raise ValueError("We could not find enough handwriting in your photo. Take it from straight above, in good "
                         "light, with at least two full lines of writing in the picture.")
    if read_pages:
        progress(.4, "Checking the words")
        try:
            for n, page in enumerate(read_pages()):
                lines, says = pages[n]
                says, left = better_words(says, page)
                pages[n] = lines, says
                log(f"page {n + 1}, Qwen3-VL: {says}, by TrOCR only: {[i + 1 for i in left]}")
        except Exception as e:                        # the samples can still be made
            log(f"Qwen3-VL did not answer ({type(e).__name__}: {e}); TrOCR's words are used")
    cases, names, drawn = cases_of(pages), "ABCDEFGH", []
    for k, (given, says) in enumerate(cases):
        progress(.4 + .5 * k / len(cases), f"Writing sample {k + 1} of {len(cases)}")
        drawn.append(write(fe, given, says, SAMPLE_TEXT, log=log))
    progress(.92, "Choosing the sample we recommend")
    top, scores = choose.best(drawn, reader)
    log(f"scores, lower is better: {[round(s.total, 2) for s in scores]}")
    (folder / "refs").mkdir(parents=True, exist_ok=True)
    (folder / "samples").mkdir(exist_ok=True)
    samples = {}
    for name, (given, says), images in zip(names, cases, drawn):
        given.save(folder / "refs" / f"{name}.png")
        ink = ballpoint.with_page_ink(ballpoint.blue_sheet(ballpoint.thinner(images)))
        (folder / "samples" / f"{name}.png").write_bytes(ballpoint.png(ink))
        samples[name] = {"says": says}
    hand = {"samples": samples, "recommended": names[top], "lines": found, "blue_pen": blue}
    (folder / "hand.json").write_text(json.dumps(hand, indent=2))
    return hand


def load_hand(folder: Path) -> dict:
    return json.loads((folder / "hand.json").read_text())


def reference(folder: Path, sample: str) -> tuple[Image.Image, str]:
    """(the lines of the photo Eruku copies, what they say)"""
    return Image.open(folder / "refs" / f"{sample}.png").convert("RGB"), load_hand(folder)["samples"][sample]["says"]
