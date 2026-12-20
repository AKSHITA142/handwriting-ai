"""Use the user's own blank notebook page (photo or scan) as the paper.

We find the printed ruled lines (and the margin line, if there is one) so the handwriting sits on them.
Runs on CPU in well under a second, so the API does it directly (no GPU job).

    tpl, info = analyse_page(Image.open("my_page.jpg"))
    save_custom_page(folder, tpl, info) ... load_custom_page(folder) -> Template
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from ml.layout.compose import A4, Template

MIN_RULES = 8                      # fewer clean lines than this -> treat the page as plain paper


def _crop_to_paper(img: Image.Image) -> Image.Image:
    """Phone photos often show the table around the page: keep the bright paper region."""
    g = np.asarray(img.convert("L").resize((400, int(400 * img.height / img.width))), dtype=np.float32)
    bright = g > max(110.0, np.percentile(g, 60) - 35)
    rows, cols = np.flatnonzero(bright.mean(1) > 0.6), np.flatnonzero(bright.mean(0) > 0.6)
    if len(rows) < 10 or len(cols) < 10:
        return img
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    if (y1 - y0) * (x1 - x0) < 0.5 * g.size:           # not sure where the paper is: keep everything
        return img
    s = img.width / 400
    return img.crop((int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s)))


def _darkness(gray: np.ndarray) -> np.ndarray:
    """How much darker each pixel is than the paper around it (removes shadows / uneven light)."""
    bg = np.asarray(Image.fromarray(gray.astype(np.uint8)).filter(ImageFilter.MedianFilter(21)), dtype=np.float32)
    return np.clip(bg - gray, 0, None)


def _peaks(score: np.ndarray, min_score: float, min_gap: int) -> list[int]:
    idx = [i for i in range(1, len(score) - 1)
           if score[i] >= min_score and score[i] >= score[i - 1] and score[i] >= score[i + 1]]
    out: list[int] = []
    for i in idx:                                      # merge peaks of one thick line
        if out and i - out[-1] < min_gap:
            if score[i] > score[out[-1]]:
                out[-1] = i
        else:
            out.append(i)
    return out


def _regular_rows(ys: list[int]) -> tuple[list[int], float]:
    """Keep the evenly spaced run of lines (drops a header bar, a torn edge, the bottom border)."""
    if len(ys) < 3:
        return [], 0.0
    gap = float(np.median(np.diff(ys)))
    keep = [ys[0]]
    for y in ys[1:]:
        d = y - keep[-1]
        if 0.75 * gap <= d <= 1.25 * gap:
            keep.append(y)
        elif d > 1.25 * gap and len(keep) < 3:          # the run so far was noise: start again here
            keep = [y]
    return keep, gap


def _straighten(page: Image.Image) -> Image.Image:
    """Phone photos are rarely level; ruled lines only stand out once they are horizontal."""
    small = page.convert("L").resize((A4[0] // 2, A4[1] // 2))
    dark = Image.fromarray(np.clip(_darkness(np.asarray(small, dtype=np.float32)) * 8, 0, 255).astype(np.uint8))
    best, best_angle = -1.0, 0.0
    for angle in np.arange(-4.0, 4.01, 0.2):
        prof = np.asarray(dark.rotate(angle, resample=Image.BILINEAR), dtype=np.float32)[:, 40:-40].mean(1)
        v = float(prof.var())
        if v > best:
            best, best_angle = v, float(angle)
    if abs(best_angle) < 0.1:
        return page
    fill = tuple(int(v) for v in np.median(np.asarray(page).reshape(-1, 3), axis=0))
    return page.rotate(best_angle, resample=Image.BICUBIC, fillcolor=fill)


def analyse_page(img: Image.Image) -> tuple[Template, dict]:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width <= img.height * 1.15:
        return _analyse(img)
    # landscape picture: a sideways photo of a page, or a wide crop of one; keep whichever shows rules
    options = [_analyse(img), _analyse(img.rotate(90, expand=True)), _analyse(img.rotate(-90, expand=True))]
    return max(options, key=lambda o: o[1]["lines"])


class PageError(ValueError):
    """Shown to the user as-is."""


def analyse_page_or_explain(img: Image.Image) -> tuple[Template, dict]:
    tpl, info = analyse_page(img)
    if info["aspect"] > 0.9 or info["aspect"] < 0.5:
        raise PageError("Please upload a photo of the whole page, upright, from straight above "
                        "(this picture is not page-shaped).")
    return tpl, info


def _analyse(img: Image.Image) -> tuple[Template, dict]:
    paper = _crop_to_paper(img)
    aspect = paper.width / paper.height                # A4 is 0.71; notebooks are 0.6-0.8
    page = _straighten(paper.resize(A4, Image.LANCZOS))
    gray = np.asarray(page.convert("L"), dtype=np.float32)
    dark = _darkness(gray)
    H, W = gray.shape

    # ruled lines: rows where most of the middle of the page is a little darker than the paper
    mid = dark[:, int(0.2 * W):int(0.9 * W)]
    row_score = (mid > 6).mean(1)
    rows, gap = _regular_rows(_peaks(row_score, 0.35, 15))
    ruled = len(rows) >= MIN_RULES and 25 <= gap <= 110

    # margin line: a column in the left quarter that is dark along most of the page height
    col_score = (dark[int(0.1 * H):int(0.9 * H), : W // 4] > 6).mean(0)
    margin_cols = _peaks(col_score, 0.55, 10)
    margin_x = int(margin_cols[-1]) if margin_cols else 0

    paper = tuple(int(v) for v in np.median(np.asarray(page).reshape(-1, 3), axis=0))
    if ruled:
        tpl = Template("custom", rule_gap=int(round(gap)), top=rows[0], bottom=max(0, H - rows[-1]),
                       margin_x=margin_x or int(0.1 * W), right=int(0.05 * W), rules=False,
                       margin_line=bool(margin_x), paper=paper)
        tpl.rows = rows
    else:                                              # plain / dotted / unknown: write on invisible lines
        tpl = Template("custom", rules=False, margin_line=bool(margin_x),
                       margin_x=margin_x or int(0.1 * W), paper=paper)
        tpl.rows = None
    tpl.background = page
    info = {"ruled": ruled, "lines": len(rows) if ruled else 0, "gap_px": round(gap, 1) if ruled else None,
            "margin": bool(margin_x), "aspect": round(aspect, 2)}
    return tpl, info


def save_custom_page(folder: Path, tpl: Template, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tpl.background.save(folder / "page.jpg", quality=90)
    thumb = tpl.background.copy()
    thumb.thumbnail((240, 340))
    thumb.save(folder / "thumb.jpg", quality=85)
    meta = {"info": info, "rule_gap": tpl.rule_gap, "top": tpl.top, "bottom": tpl.bottom, "margin_x": tpl.margin_x,
            "right": tpl.right, "margin_line": tpl.margin_line, "paper": list(tpl.paper), "rows": tpl.rows}
    (folder / "page.json").write_text(json.dumps(meta))


def load_custom_page(folder: Path) -> Template:
    m = json.loads((folder / "page.json").read_text())
    tpl = Template("custom", rule_gap=m["rule_gap"], top=m["top"], bottom=m["bottom"], margin_x=m["margin_x"],
                   right=m["right"], rules=False, margin_line=m["margin_line"], paper=tuple(m["paper"]))
    tpl.rows = m["rows"]
    tpl.background = Image.open(folder / "page.jpg").convert("RGB")
    return tpl
