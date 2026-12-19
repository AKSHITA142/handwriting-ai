"""Pages in -> StyleProfile out. Runs once when a user uploads their notebook pages.

    pages -> extract_lines -> check_reference -> (TrOCR tag) -> metrics -> quality score
          -> pick 20 reference lines that cover the most characters -> StyleProfile (+ every line kept)

TrOCR text is only used internally (which letters a line contains). Eruku itself needs no
transcription (Day 1, experiment 4), so a misread never reaches the generator.
"""
from __future__ import annotations

import json
import string
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image

from ml.core.types import StyleLine, StyleProfile
from ml.style.lines import extract_lines
from ml.style.metrics import line_metrics, page_metrics
from ml.style.reference_check import check_reference

N_REFERENCES = 20
REQUIRED_CHARS = string.ascii_lowercase + string.ascii_uppercase + string.digits + ".,:;!?()'\"-/%@&=+"

# Text the app asks users to copy onto one page so every character is seen at least once.
COVERAGE_TEXT = (
    "The quick brown fox jumps over the lazy dog.\n"
    "Pack my box with five dozen liquor jugs!\n"
    "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG\n"
    "0 1 2 3 4 5 6 7 8 9 = 25% + 9.8 m/s\n"
    "Is it (really) 10:45? \"Yes\"; e-mail: me@notes_v2 'ok'"
)

ReadFn = Callable[[Image.Image], str]


def _quality(verdict: str, m: dict) -> float:
    base = {"good": 1.0, "weak": 0.55, "skip": 0.0}[verdict]
    dark = float(np.clip(m["darkness"] / 0.6, 0.5, 1.0))          # faint / blurry ink scores lower
    length = min(1.0, m["width64"] / 600) ** 0.5                   # longer lines show more letters
    return round(base * dark * length, 3)


def _pick_references(lines: list[StyleLine], n: int) -> list[StyleLine]:
    """Greedy: highest quality first, with a bonus for characters not yet covered."""
    pool = [l for l in lines if l.verdict != "skip"]
    chosen, seen = [], set()
    while pool and len(chosen) < n:
        best = max(pool, key=lambda l: l.quality_score + 0.03 * len(set(l.transcription) - seen))
        chosen.append(best)
        seen |= set(best.transcription)
        pool.remove(best)
    for l in chosen:
        l.is_reference = True
    return chosen


def build_profile(user_id: str, pages: Iterable[tuple[str, Image.Image]], out_dir: str | Path,
                  read_fn: ReadFn | None = None, n_references: int = N_REFERENCES
                  ) -> tuple[StyleProfile, list[StyleLine]]:
    out = Path(out_dir)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    all_lines: list[StyleLine] = []
    metrics, page_ms = [], []
    for page_name, photo in pages:
        dbg: dict = {}
        crops = extract_lines(photo, debug=dbg)
        page_ms.append(page_metrics(dbg.get("boxes", []), dbg.get("width", 1)))
        boxes = dbg.get("boxes", [])
        pw, ph = dbg.get("width", 0), dbg.get("height", 0)
        for k, crop in enumerate(crops):
            text = read_fn(crop) if read_fn else ""
            tidy, q = check_reference(crop, text)
            b = boxes[k] if k < len(boxes) else None
            if b and q["verdict"] == "good" and (b["y0"] <= 0 or b["y1"] >= ph or b["x1"] >= pw):
                # line touches the photo border: likely cut off, or holds bits of the next line
                q.update(verdict="weak", why="touches page edge")
            m = line_metrics(tidy, text)
            lid = f"{page_name}_L{k:02d}"
            path = out / "lines" / f"{lid}.png"
            tidy.save(path)
            all_lines.append(StyleLine(id=lid, image_path=str(path), transcription=text,
                                       quality_score=_quality(q["verdict"], m),
                                       verdict=q["verdict"], width64=q["width64"], page=page_name))
            if q["verdict"] != "skip":
                metrics.append(m)

    refs = _pick_references(all_lines, n_references)

    def med(key, rows, default=0.0):
        vals = [r[key] for r in rows if r.get(key)]
        return float(np.median(vals)) if vals else default

    x_height = med("x_height_px", metrics)
    seen = set("".join(l.transcription for l in all_lines if l.verdict != "skip"))
    profile = StyleProfile(
        user_id=user_id,
        reference_lines=refs,
        all_line_ids=[l.id for l in all_lines],
        avg_char_width_px=med("char_width_px", metrics),
        x_height_px=x_height,
        slant_deg=med("slant_deg", metrics),
        line_spacing_px=med("line_spacing_xh", page_ms) * x_height,
        word_gap_px=med("word_gap_px", metrics),
        margin_left_frac=med("margin_left_frac", page_ms),
        missing_chars="".join(c for c in REQUIRED_CHARS if c not in seen),
    )
    save_profile(profile, out / "profile.json")
    return profile, all_lines


def select_reference(profile: StyleProfile, text: str, avoid_ids: Iterable[str] = ()) -> StyleLine:
    """Reference for one output line: good quality + shares the most characters with `text`.
    `avoid_ids` (e.g. the reference used for the previous line) adds natural variation."""
    want = {c for c in text if not c.isspace()}
    avoid = set(avoid_ids)

    def score(l: StyleLine) -> float:
        overlap = len(want & set(l.transcription)) / max(1, len(want))
        return l.quality_score + 0.6 * overlap - (1.0 if l.id in avoid else 0.0)

    return max(profile.reference_lines, key=score)


def save_profile(profile: StyleProfile, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(profile), indent=2))


def load_profile(path: str | Path) -> StyleProfile:
    d = json.loads(Path(path).read_text())
    d["reference_lines"] = [StyleLine(**l) for l in d["reference_lines"]]
    return StyleProfile(**d)
