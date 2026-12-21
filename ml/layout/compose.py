"""Place generated lines on notebook pages and save a PDF.

Size comes from the writer's own proportions (x-height vs line spacing measured on their pages),
so the output looks like their notebook, not like a font. Small random changes per line
(start position, baseline, tilt, size) keep it from looking machine-made.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from ml.core.types import PlannedLine, StyleProfile

DPI = 150
A4 = (1240, 1754)                      # A4 at 150 dpi: every layout number below is in these units
RENDER = 2                             # pages are drawn at RENDER x that size (300 dpi), so strokes stay
                                       # smooth when printed or zoomed; layout and line breaks do not change
PDF_QUALITY = 92                       # JPEG quality inside the PDF (Pillow's default 75 blurs thin strokes)


@dataclass
class Template:
    name: str
    rule_gap: int = 50                 # distance between ruled lines (px); ~8.5 mm at 150 dpi
    top: int = 170                     # first ruled line
    bottom: int = 90
    margin_x: int = 150                # red margin line; text starts just right of it
    right: int = 70
    rules: bool = True
    margin_line: bool = True
    paper: tuple = (252, 252, 247)
    rule_color: tuple = (150, 185, 225)
    margin_color: tuple = (225, 120, 120)
    ink: tuple = (22, 32, 78)          # blue-black ball pen
    rows: list | None = None           # custom page: y of every ruled line found on the photo
    background: Image.Image | None = field(default=None, repr=False)   # custom page: the photo itself


TEMPLATES = {
    "ruled": Template("ruled"),
    "ruled_wide": Template("ruled_wide", rule_gap=60),
    "plain": Template("plain", rules=False, margin_line=False, paper=(255, 255, 255)),
}


def page_geometry(profile: StyleProfile, t: Template) -> dict:
    """Scale from Eruku's 64-px lines to the page, and how much text fits on one line."""
    ratio = (profile.line_spacing_px / profile.x_height_px) if profile.x_height_px and profile.line_spacing_px else 2.7
    target_xh = float(np.clip(t.rule_gap / ratio, 0.28 * t.rule_gap, 0.45 * t.rule_gap))
    scale = target_xh / (profile.x_height_px or 16)
    x0 = t.margin_x + 12 if t.margin_line else max(t.margin_x, int((profile.margin_left_frac or 0.08) * A4[0]))
    usable = A4[0] - x0 - t.right
    return {"scale": scale, "x0": x0, "usable_px": usable, "capacity_64": usable / scale * 0.97,
            "lines_per_page": len(t.rows) if t.rows else (A4[1] - t.top - t.bottom) // t.rule_gap + 1}


def _blank_page(t: Template, r: int = 1) -> Image.Image:
    """r: drawing scale (RENDER for real pages); positions are given in 150-dpi units."""
    size = (A4[0] * r, A4[1] * r)
    if t.background is not None:                       # the user's own notebook page
        return t.background.resize(size, Image.Resampling.LANCZOS) if t.background.size != size else t.background.copy()
    page = Image.new("RGB", size, t.paper)
    d = ImageDraw.Draw(page)
    if t.rules:
        for y in range(t.top, A4[1] - t.bottom + 1, t.rule_gap):
            d.line([(0, y * r), (size[0], y * r)], fill=t.rule_color, width=2 * r)
    if t.margin_line:
        d.line([(t.margin_x * r, 0), (t.margin_x * r, size[1])], fill=t.margin_color, width=2 * r)
    return page


def _baseline(gray: np.ndarray) -> int:
    """Row where the letters sit: bottom of the x-height band."""
    proj = (gray < 160).sum(1)
    if not proj.any():
        return int(gray.shape[0] * 0.7)
    core = np.flatnonzero(proj >= 0.5 * proj.max())
    return int(core.max())


def _x_height(gray: np.ndarray) -> float:
    proj = (gray < 160).sum(1)
    if not proj.any():
        return 0.0
    core = np.flatnonzero(proj >= 0.5 * proj.max())
    return float(core.max() - core.min() + 1)


def _place(page: Image.Image, line: Image.Image, x: int, rule_y: int, scale: float, max_w: int,
           t: Template, rng: random.Random, center: bool = False, target_xh: float = 0.0,
           stages: dict | None = None, r: int = 1) -> None:
    """Positions/sizes in 150-dpi units; r = drawing scale of the page.
    stages: if a dict is given, the intermediate images are stored in it (debug view)."""
    x, rule_y, scale, max_w, target_xh = x * r, rule_y * r, scale * r, max_w * r, target_xh * r
    # every line gets the same letter size: scale by its own x-height (within +-30% of the default)
    own = _x_height(np.array(line.convert("L")))
    s = scale
    if target_xh and own:
        s = float(np.clip(target_xh / own, 0.7 * scale, 1.3 * scale))
    s *= rng.uniform(0.98, 1.02)
    w, h = line.size
    if w * s > max_w:                                  # never run past the right edge
        s = max_w / w
    resized = line.convert("L").resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    img = resized.rotate(rng.uniform(-0.35, 0.35), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    g = np.array(img)
    base = _baseline(g)
    # darker = more ink: full ink from grey 60 down (restore_ink puts a line's ink at ~55), none above 232.
    # Tuned so stroke thickness / letter height matches the writer's own pen (0.147 measured on their
    # reference lines; the old 235/175 curve without restore_ink gave 0.131 = strokes too thin, the
    # "faded pen" look; this one gives 0.150)
    alpha = np.clip((232.0 - g) * (255.0 / 172.0), 0, 255).astype(np.uint8)
    ink = Image.new("RGB", img.size, t.ink)
    if center:
        x = x + (max_w - img.width) // 2
    y = rule_y - base - 2 * r + int(round(rng.uniform(-1.2, 1.2) * r))
    page.paste(ink, (int(x), int(y)), Image.fromarray(alpha))
    if stages is not None:
        stages.update(resized=resized, rotated=img, alpha=Image.fromarray(alpha), scale=s,
                      box=(int(x), int(y), int(x) + img.width, int(y) + img.height))


def compose_pages(planned: list[PlannedLine], images: list[Image.Image | None], profile: StyleProfile,
                  template: str | Template = "ruled", seed: int = 7,
                  trace: list | None = None) -> list[Image.Image]:
    """trace: if a list is given, one dict of intermediate images per written line is appended (debug)."""
    t = TEMPLATES[template] if isinstance(template, str) else template
    geo = page_geometry(profile, t)
    rng = random.Random(seed)
    xh_page = geo["scale"] * (profile.x_height_px or 16)
    pages, page, row = [], None, 0
    for pl, img in zip(planned, images):
        if page is None or row >= geo["lines_per_page"]:
            page = _blank_page(t, RENDER); pages.append(page); row = 0
            if not pl.runs:                            # no empty line at the top of a page
                continue
        rule_y = t.rows[row] if t.rows else t.top + row * t.rule_gap
        if img is not None:
            x = geo["x0"] + pl.indent_px * geo["scale"] + rng.uniform(-0.25, 0.35) * xh_page
            st = {"page": len(pages) - 1, "row": row, "text": pl.text} if trace is not None else None
            _place(page, img, x, rule_y, geo["scale"], int(A4[0] - t.right - x), t, rng,
                   center=pl.is_heading, target_xh=xh_page, stages=st, r=RENDER)
            if trace is not None and st is not None:
                trace.append(st)
        row += 1
    return pages


def save_pdf(pages: list[Image.Image], path) -> None:
    """path: a file name or an open binary file."""
    dpi = DPI * pages[0].width / A4[0]
    pages[0].save(path, format="PDF", save_all=True, append_images=pages[1:], resolution=dpi,
                  quality=PDF_QUALITY, subsampling=0)      # subsampling=0: keep the blue ink's edges crisp
