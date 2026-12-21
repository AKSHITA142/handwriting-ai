"""Stage-by-stage view of one handwriting line, to see where strokes lose ink.

Reference side (your notebook photo -> what Eruku copies the style from):
  1 original photo  2 preprocessed (lighting flattened)  3 extracted line
  4 processed reference (tidied)  4b reference as Eruku sees it (64 px tall)
Generation side (Eruku's line -> the PDF):
  5 raw Eruku line  6 after speck removal  6a after ink clean-up  6b resized + tilted for the page
  6c ink mask (how strongly each pixel is inked)  7 line on the page  7b after saving the PDF

Every stage uses the same functions as the real pipeline (no copies), so what you see is what runs.
Numbers per stage: how dark the darkest ink is, how much ink is visible, and how many separate
ink pieces there are (a jump in pieces = strokes breaking apart).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ml.core.types import PlannedLine, Run, StyleProfile
from ml.generate.postprocess import remove_trailing_specks, restore_ink
from ml.layout.compose import TEMPLATES, Template, compose_pages, save_pdf
from ml.style.lines import extract_lines
from ml.style.reference_check import check_reference

ERUKU_H = 64
VISIBLE = 200            # a pixel lighter than this (0 black .. 255 white) hardly reads as ink on paper


def ink_stats(img: Image.Image) -> dict:
    """Darkness and continuity numbers for one stage image."""
    g = np.array(img.convert("L"))
    ink = g < VISIBLE
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    pieces = int((stats[1:, cv2.CC_STAT_AREA] >= 2).sum()) if n > 1 else 0
    vals = g[g < 235]
    return {
        "size": f"{img.width}x{img.height}",
        "darkest": int(g.min()),
        "ink_median": int(np.median(vals)) if vals.size else 255,
        "visible_ink_px": int(ink.sum()),
        "faint_px": int(((g >= VISIBLE) & (g < 235)).sum()),   # drawn, but too pale to read as ink
        "pieces": pieces,
    }


def _alpha_view(alpha: Image.Image) -> Image.Image:
    """Ink mask shown as black ink on white (255 alpha = full ink)."""
    return Image.fromarray(255 - np.array(alpha))


def pdf_roundtrip(page: Image.Image) -> Image.Image:
    """The page exactly as stored inside the PDF (Pillow saves RGB pages as JPEG inside the PDF)."""
    buf = io.BytesIO()
    save_pdf([page], buf)                               # exactly how the real PDF is written
    try:
        import fitz                                     # pymupdf: pull the stored image back out
        doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
        xref = doc[0].get_images(full=True)[0][0]
        return Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")
    except Exception:                                   # no pymupdf: same JPEG encoder Pillow uses
        jb = io.BytesIO()
        page.save(jb, format="JPEG", quality=92, subsampling=0)
        return Image.open(jb).convert("RGB")


# ---------------------------------------------------------------------------------------------
def trace_reference(photo: Image.Image, line_index: int = 0) -> list[tuple[str, Image.Image]]:
    """Stages 1-4 for one line of a notebook photo."""
    dbg: dict = {}
    crops = extract_lines(photo, debug=dbg)
    if not crops:
        raise ValueError("no handwriting lines found on this photo")
    k = min(line_index, len(crops) - 1)
    tidy, q = check_reference(crops[k])
    w, h = tidy.size
    seen = tidy.convert("RGB").resize((max(64, round(w * ERUKU_H / h)), ERUKU_H), Image.Resampling.LANCZOS)  # as style_latents
    b = dbg["boxes"][k]
    return [
        ("1 original photo", photo.convert("RGB")),
        ("2 preprocessed (lighting flattened)", Image.fromarray(dbg["norm"]).convert("L")),
        ("2b line region in preprocessed", Image.fromarray(dbg["norm"][b["y0"]:b["y1"], b["x0"]:b["x1"]])),
        ("3 extracted line", crops[k]),
        (f"4 processed reference ({q['verdict']})", tidy),
        ("4b reference as Eruku sees it (64 px)", seen),
    ]


def on_page(cleaned: Image.Image, text: str, profile: StyleProfile,
            template: str | Template = "ruled", seed: int = 7) -> Image.Image:
    """An already cleaned line placed on a page and cut out of the stored PDF (what the user sees)."""
    trace: list = []
    planned = [PlannedLine(runs=[Run("text", text)], block_index=0)]
    page = compose_pages(planned, [cleaned], profile, template, seed=seed, trace=trace)[0]
    x0, y0, x1, y1 = trace[0]["box"]
    return pdf_roundtrip(page).crop((max(0, x0 - 6), max(0, y0 - 6), x1 + 6, y1 + 6))


def trace_generated(raw: Image.Image, text: str, profile: StyleProfile,
                    template: str | Template = "ruled", seed: int = 7) -> list[tuple[str, Image.Image]]:
    """Stages 5-7 for one generated line, through the real composer."""
    despecked = remove_trailing_specks(raw, text)
    cleaned = restore_ink(despecked)
    trace: list = []
    planned = [PlannedLine(runs=[Run("text", text)], block_index=0)]
    page = compose_pages(planned, [cleaned], profile, template, seed=seed, trace=trace)[0]
    st = trace[0]
    x0, y0, x1, y1 = st["box"]
    pad = 6
    box = (max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad)
    stored = pdf_roundtrip(page)
    t = TEMPLATES[template] if isinstance(template, str) else template
    on_white = Image.new("RGB", st["rotated"].size, (255, 255, 255))
    on_white.paste(Image.new("RGB", on_white.size, t.ink), (0, 0), st["alpha"])
    return [
        ("5 raw Eruku line", raw.convert("L")),
        ("6 after speck removal", despecked.convert("L")),
        ("6a after ink clean-up", cleaned.convert("L")),
        (f"6b resized x{st['scale']:.2f} + tilted", st["rotated"]),
        ("6c ink mask (black = full ink)", _alpha_view(st["alpha"])),
        ("6d ink colour on white", on_white),
        ("7 line on the page", page.crop(box)),
        ("7b after saving the PDF", stored.crop(box)),
    ]


# ---------------------------------------------------------------------------------------------
def _label_font(size: int = 15):
    for f in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact_sheet(stages: list[tuple[str, Image.Image]], height: int = 120, width: int = 1500,
                  zoom_crop: tuple[float, float] | None = None) -> Image.Image:
    """All stages stacked, each scaled to the same height, with its label and numbers.

    zoom_crop=(a, b): show only that horizontal fraction of each image (e.g. (0, 0.3) = first 30%),
    enlarged with hard pixels so single-pixel gaps are visible."""
    font = _label_font()
    rows = []
    for name, img in stages:
        im = img.convert("RGB")
        if zoom_crop:
            a, b = zoom_crop
            im = im.crop((int(a * im.width), 0, max(int(a * im.width) + 1, int(b * im.width)), im.height))
        s = height / im.height
        if im.width * s > width:
            s = width / im.width
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))),
                       Image.Resampling.NEAREST if zoom_crop else Image.Resampling.LANCZOS)
        st = ink_stats(img)
        label = (f"{name}   |   darkest {st['darkest']}, ink median {st['ink_median']}, "
                 f"visible ink {st['visible_ink_px']} px, too-faint {st['faint_px']} px, pieces {st['pieces']}")
        row = Image.new("RGB", (width, im.height + 26), (255, 255, 255))
        ImageDraw.Draw(row).text((4, 3), label, fill=(170, 30, 30), font=font)
        row.paste(im, (0, 24))
        rows.append(row)
    sheet = Image.new("RGB", (width, sum(r.height + 8 for r in rows)), (230, 230, 230))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8
    return sheet


def save_stages(stages: list[tuple[str, Image.Image]], out_dir: str | Path, prefix: str = "") -> dict:
    """Each stage as its own PNG + numbers in stats.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, img in stages:
        fname = prefix + name.split(" (")[0].replace(" ", "_").replace("+", "").replace("__", "_") + ".png"
        img.save(out / fname)
        stats[name] = ink_stats(img)
    (out / f"{prefix}stats.json").write_text(json.dumps(stats, indent=1))
    return stats
