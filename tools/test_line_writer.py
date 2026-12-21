"""Local test (no GPU) for reference ranking and break-aware retries in ml/generate/line_writer.py.

A fake Eruku draws text in a font. Writing "from" reference `bad` it cuts gaps into every stroke
(like Eruku's strip seams); a fresh random draw of `good`/`ok` is broken 1 time in 3.

    python tools/test_line_writer.py
"""
from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ml.core.types import StyleLine, StyleProfile  # noqa: E402
from ml.generate.eruku_fast import RawLine  # noqa: E402
from ml.generate.line_writer import (choose_page_references, rank_references,  # noqa: E402
                                     write_lines)
from ml.generate.postprocess import pieces_per_letter, restore_ink  # noqa: E402

FONT = ImageFont.load_default(size=40)
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def draw(text: str, broken: bool) -> Image.Image:
    im = Image.new("L", (max(40, 22 * len(text)), 64), 255)
    ImageDraw.Draw(im).text((4, 8), text, fill=40, font=FONT)
    if broken:                                       # white seams every 6 px: strokes fall apart
        a = np.array(im)
        a[:, ::6] = 255
        a[:, 1::6] = 255
        im = Image.fromarray(a)
    return im


class SeamFE:
    """style_latents returns the reference id (+ whether it is a fresh random draw)."""

    def __init__(self, ids_by_path: dict[str, str]):
        self.ids = ids_by_path
        self.rng = random.Random(3)
        self.calls: list[tuple[str, bool, int]] = []

    def style_latents(self, img, sample=True):
        return (self.ids[img.filename], sample)

    def generate(self, style, texts, max_new_tokens=None):
        ref, sample = style
        self.calls.append((ref, sample, len(texts)))
        out = []
        for t in texts:
            broken = ref == "bad" or (sample and self.rng.random() < 0.34)
            out.append(RawLine(draw(t, broken), True, 10))
        return out


def main():
    tmp = Path(tempfile.mkdtemp())
    refs, ids = [], {}
    for rid, q in (("bad", 1.0), ("good", 0.95), ("ok", 0.9), ("spare", 0.6)):
        path = tmp / f"{rid}.png"
        text = "Hello there this is my everyday handwriting"
        draw(text, False).save(path)
        ids[str(path)] = rid
        refs.append(StyleLine(id=rid, image_path=str(path), transcription=text, quality_score=q,
                              is_reference=True))
    prof = StyleProfile(user_id="t", reference_lines=refs, avg_char_width_px=17, x_height_px=16)

    # before ranking: the highest image quality wins, even though Eruku writes badly from it
    before = [l.id for l in choose_page_references(prof, ["any text"], 3)]
    check("without ranking, quality decides", before[0] == "bad", str(before))

    fe: Any = SeamFE(ids)
    rank_references(fe, prof, read_fn=None, top=3, log=lambda m: None)
    scores = {l.id: l.gen_score for l in prof.reference_lines}
    bad, good, ok = (scores[k] or 0.0 for k in ("bad", "good", "ok"))
    check("ranking scores the broken reference worst", bad > good and bad > ok,
          str(scores))
    check("untested reference has no score", scores["spare"] is None)
    check("writer's own joined-up level measured", prof.own_pieces_per_letter is not None,
          str(prof.own_pieces_per_letter))
    check("ranking uses no randomness", all(not s for _, s, _ in fe.calls))
    after = [l.id for l in choose_page_references(prof, ["any text"], 2)]
    check("after ranking, the broken reference is not used", "bad" not in after and "spare" not in after, str(after))

    # retries: fresh draws are broken 1 time in 3; broken ones get retried with the same reference
    texts = [f"line number {k} with several words" for k in range(12)]
    fe.calls.clear()
    out = [g for g in write_lines(fe, prof, texts, read_fn=None, k_refs=2, log=lambda m: None) if g]
    limit = (prof.own_pieces_per_letter or 1) * 1.15
    still = sum(pieces_per_letter(g.image, g.text) > limit for g in out)
    retried = sum(g.attempts > 1 for g in out)
    check("broken lines were retried", retried > 0, f"{retried} of {len(texts)}")
    check("retries reuse the same reference with a fresh draw",
          any(s for _, s, _ in fe.calls[2:]), str(fe.calls))
    check("at most 3 tries per line", max(g.attempts for g in out) <= 3)
    check("almost no broken lines left", still <= 1, f"{still} left")
    clean = [g for g in out if g.attempts == 1]
    check("lines that came out fine were not retried",
          all(pieces_per_letter(g.image, g.text) <= limit for g in clean))

    # old profile JSON (no gen_score / own_pieces_per_letter) still loads and works
    from ml.style.profile import load_profile, save_profile
    save_profile(prof, tmp / "p.json")
    import json
    d = json.loads((tmp / "p.json").read_text())
    d.pop("own_pieces_per_letter")
    for l in d["reference_lines"]:
        l.pop("gen_score")
    (tmp / "old.json").write_text(json.dumps(d))
    old = load_profile(tmp / "old.json")
    check("old profile loads", old.reference_lines[0].gen_score is None and old.own_pieces_per_letter is None)
    fe2: Any = SeamFE(ids)
    out2 = write_lines(fe2, old, texts[:3], read_fn=None, log=lambda m: None)
    check("old profile: no break retries without a baseline", all(g and g.attempts == 1 for g in out2))

    # restore_ink keeps letters apart: the seams test font is not glued into one blob
    g = restore_ink(draw("a b c d e", False))
    check("separate letters stay separate", pieces_per_letter(g, "abcde") >= 0.8)

    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
