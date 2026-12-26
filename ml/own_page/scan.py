"""A careless photo of a notebook page -> the page alone, straight and evenly lit.

The printed lines do the work. They are followed from the middle of the page to both sides: where they end is the
edge of the paper, where they bend sharply is the fold to the next page. The four corners that gives take out the
perspective; pulling every line straight takes out the curve of the paper. Only OpenCV, no model, no GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

W, H = 2480, 3508                  # A4 at 300 dpi
LONG = 1600                        # the photo is searched at this size
STEP = 5                           # px between two points of a followed line
MIN_LINES = 8                      # fewer: a page without lines
LEFT_SPACE = .13                   # of the width, on a page without a margin line


NO_PAGE = "We could not find a whole page in this photo. Please take a new photo with the whole page in it."


class PageProblem(ValueError):
    """The photo cannot be used. Shown to the user as it is."""


@dataclass
class Page:
    image: Image.Image             # W x H, only the page
    rows: list[float]              # y of every line to write on
    left: float                    # writing starts right of this: the margin line, or a space of our own
    margin: bool                   # is there a printed margin line
    lines: int                     # printed lines found, 0 = plain page
    corners: list = field(default_factory=list)   # of the page, in the photo


def scan(photo: Image.Image, turn: bool = True) -> Page:
    im = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
    if min(im.shape[:2]) < 500:
        raise PageProblem("This photo is too small. Please take a new photo of the whole page.")
    best = (0., None)
    for sheet in (None, _bright_sheet(im)):                      # everywhere, and only on the bright sheet if there is one
        if sheet is None and best[1]:
            continue
        turned, lines = _find_lines(im, sheet)
        if lines:
            left, right, lines, sure = _sides(lines, turned)
            if len(lines) >= MIN_LINES and sure > best[0]:
                best = (sure, (turned, lines, left, right))
    if not best[1]:
        return _plain(im)
    page = _flatten(*best[1])
    if im.shape[1] > im.shape[0] and turn:                       # taken sideways: the margin line belongs on the left
        flat = np.array(page.image)
        here = _margin(flat, np.array(page.rows))[2]
        if _margin(flat[::-1, ::-1], np.array([H - y for y in page.rows[::-1]]))[2] > here:
            return scan(Image.fromarray(im[::-1, ::-1].copy()), turn=False)
    return page


# ---- the printed lines ---------------------------------------------------------------------------

def _dark(im: np.ndarray, size: int = 21) -> np.ndarray:
    """How much darker than the paper around it, in the channel that shows it best."""
    out = [cv2.medianBlur(c, size).astype(np.float32) - cv2.GaussianBlur(c, (0, 0), .8) for c in cv2.split(im)]
    return np.clip(np.max(out, 0), 0, 60)


def _turn(im: np.ndarray, angle: float, fill=(0, 0, 0)) -> np.ndarray:
    h, w = im.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = round(w * c + h * s), round(w * s + h * c)
    m[:, 2] += (nw - w) / 2, (nh - h) / 2
    return cv2.warpAffine(im, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=fill)


def _tilt(dark: np.ndarray) -> tuple[float, float]:
    """The angle at which the lines are level, and how clearly they show there."""
    k = 700 / max(dark.shape)
    small = cv2.resize(np.minimum(dark, 25), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = small.shape

    def sharp(a):
        r = _turn(small, a)
        n = _turn(np.ones_like(small), a)
        cy, cx = r.shape[0] // 2, r.shape[1] // 2
        box = np.s_[cy - int(.42 * h):cy + int(.42 * h), cx - int(.3 * w):cx + int(.3 * w)]
        p = r[box].sum(1) / np.maximum(n[box].sum(1), w * .15)
        return float(np.diff(p).std())

    best = max(np.arange(-44, 45, 2.), key=sharp)
    best = max(np.arange(best - 2, best + 2.1, .4), key=sharp)
    return best, sharp(best)


def _seeds(dark: np.ndarray) -> tuple[int, list[int]]:
    """The column where the most evenly spaced lines cross, and their heights there."""
    h, w = dark.shape
    best = (0, [])
    for x in np.linspace(.2 * w, .8 * w, 13).astype(int):
        p = cv2.GaussianBlur(dark[:, x - 20:x + 21].mean(1).reshape(-1, 1), (1, 5), 1).ravel()
        top = np.array([p[max(0, y - 6):y + 7].max() for y in range(h)])
        ys = np.flatnonzero((p == top) & (p > 2.2))
        if len(ys) < MIN_LINES:
            continue
        strong = np.median(np.sort(p[ys])[-min(len(ys), 25):])
        run = _regular([int(y) for y in ys if p[y] > .3 * strong])
        if len(run) > len(best[1]):
            best = (int(x), run)
    return best


def _regular(ys: list[int]) -> list[int]:
    """The longest run of evenly spaced heights. The spacing may change slowly (perspective); one may be missing."""
    best: list[int] = []
    for i in range(len(ys)):
        for j in range(i + 1, min(i + 4, len(ys))):
            run, gap = [ys[i], ys[j]], ys[j] - ys[i]
            if gap < 11:
                continue
            while True:
                near = [(abs(y - run[-1] - k * gap), k, y) for y in ys if y > run[-1] for k in (1, 2)
                        if abs(y - run[-1] - k * gap) < .16 * gap * k]
                if not near:
                    break
                _, k, y = min(near, key=lambda t: (t[1], t[0]))
                gap = .7 * gap + .3 * (y - run[-1]) / k
                run.append(y)
            if len(run) > len(best):
                best = run
    # a header or bottom line often stands a little further away
    if len(best) >= MIN_LINES:
        for side in (-1, 1):
            end = best[0] if side < 0 else best[-1]
            gap = abs(best[1] - best[0]) if side < 0 else abs(best[-1] - best[-2])
            more = [y for y in ys if .6 * gap < side * (y - end) < 1.45 * gap]
            if more:
                best = sorted({*best, min(more, key=lambda y: abs(abs(y - end) - gap))})
    return best


def _follow(dark: np.ndarray, x0: int, y0: int, gap: float) -> np.ndarray:
    """One line from (x0, y0) to both sides, as far as it goes: points (x, y)."""
    h, w = dark.shape
    reach = max(3, int(.16 * gap))
    out = [(x0, float(y0))]
    level = dark[max(0, y0 - 1):y0 + 2, max(0, x0 - 20):x0 + 21].max(0).mean()
    for side in (1, -1):
        x, y, slope, lost, part = x0, float(y0), 0., 0, []
        while 3 < x + side * STEP < w - 3 and lost * STEP < max(26, .045 * w):
            x += side * STEP
            y += slope * STEP
            a = int(round(y)) - reach
            if a < 1 or a + 2 * reach + 1 >= h:
                break
            p = dark[a:a + 2 * reach + 1, x - 3:x + 4].mean(1)
            n = int(p.argmax())
            if p[n] - np.median(p) < max(1.5, .25 * level):      # nothing there, or a line from top to bottom crosses
                lost += 1
                continue
            lost, new = 0, float(a + n)
            slope = float(np.clip(.8 * slope + .2 * (new - y + slope * STEP) / STEP, -.8, .8))
            y = new
            part.append((x, y))
        out = out + part if side > 0 else part[::-1] + out
    out = np.array(out)
    wide = np.pad(out[:, 1], 3, "edge")                          # single points that jump
    out[:, 1] = np.median(np.stack([wide[i:len(wide) - 6 + i] for i in range(7)]), 0)
    return out


def _bright_sheet(im: np.ndarray) -> np.ndarray | None:
    """Mask of a bright page on something darker (a wooden table has lines too), None if there is no clear one."""
    k = 700 / max(im.shape[:2])
    s = cv2.GaussianBlur(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 2)
    light = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)[:, :, 0]
    _, mask = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2 or not .03 < (mask == 0).mean() < .8:
        return None
    if np.median(light[mask > 0]) - np.median(light[mask == 0]) < 35:
        return None
    sheet = (lab == 1 + int(st[1:, 4].argmax())).astype(np.uint8)
    hull = cv2.convexHull(max(cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea))
    sheet = cv2.fillPoly(np.zeros_like(sheet), [hull], 1)
    return sheet if .15 < sheet.mean() else None


def _find_lines(im: np.ndarray, sheet: np.ndarray | None):
    """(the photo with level lines, its lines in full-size px or None). sheet: look only there."""
    k = LONG / max(im.shape[:2])
    small = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    look = np.ones(small.shape[:2], np.float32)
    if sheet is not None:
        look = cv2.erode(cv2.resize(sheet, small.shape[1::-1], interpolation=cv2.INTER_NEAREST), np.ones((7, 7))).astype(np.float32)
    options = []
    for quarter in (0, 1):
        s = np.rot90(small, quarter).copy()
        options.append((*_tilt(_dark(s) * np.rot90(look, quarter)), quarter))
    tilt, _, quarter = max(options, key=lambda o: o[1])
    full = np.rot90(im, quarter).copy()
    look = np.rot90(look, quarter).copy()
    if abs(tilt) >= .4:
        full, look = _turn(full, tilt), (_turn(look, tilt) > .5).astype(np.float32)
    s = cv2.resize(full, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    dark = _dark(s) * cv2.resize(look, s.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    x0, ys = _seeds(dark)
    if len(ys) < MIN_LINES:
        return full, None
    gap = float(np.median(np.diff(ys)))
    upright = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(9, int(.6 * gap)), 1), np.uint8))
    level = np.clip(dark - 1.3 * cv2.dilate(upright, np.ones((3, 5), np.uint8)), 0, None)   # without the margin line and the fold
    lines = [_follow(level, x0, y, gap) for y in ys]
    return full, [ln / k for ln in lines if len(ln) * STEP > .25 * s.shape[1]]


# ---- the sides of the page -----------------------------------------------------------------------

def _agree(points: list[tuple[float, float]], near: float) -> tuple[np.ndarray, int]:
    """x = a*y + b that most points agree with."""
    p = np.array(points, float)
    best, count = np.array([0., np.median(p[:, 0])]), 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            dy = p[j, 1] - p[i, 1]
            if abs(dy) < 1:
                continue
            a = (p[j, 0] - p[i, 0]) / dy
            if abs(a) > .6:
                continue
            ok = abs(a * p[:, 1] + p[i, 0] - a * p[i, 1] - p[:, 0]) < near
            if ok.sum() > count:
                best, count = np.polyfit(p[ok, 1], p[ok, 0], 1), int(ok.sum())
    return best, count


def _bends(line: np.ndarray, reach: float) -> list[tuple[float, float, float]]:
    """Where a line changes direction at once: [(x, y, how much)] or nothing."""
    x, y = line[:, 0], line[:, 1]
    far, near = 1.2 * reach, .3 * reach                          # not at the point itself: a crossing line disturbs it
    grid = np.arange(x[0] + far, x[-1] - far, reach / 6)
    if not len(grid):
        return []
    f = lambda q: np.interp(q, x, y)
    bend = abs((f(grid + far) - f(grid + near)) - (f(grid - near) - f(grid - far))) / (far - near)
    i = int(bend.argmax())
    return [(float(grid[i]), float(f(grid[i])), float(bend[i]))] if bend[i] > .16 else []


def _fold_line(im: np.ndarray, guess: np.ndarray, y0: float, y1: float) -> np.ndarray:
    """The dark line of the fold itself, close to where the printed lines bend."""
    k = LONG / max(im.shape[:2])
    light = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).min(2).astype(np.float32)
    soft = cv2.blur(light, (5, 9))
    valley = np.minimum(np.roll(soft, 9, 1), np.roll(soft, -9, 1)) - cv2.GaussianBlur(light, (0, 0), 1)
    valley = np.clip(valley, -8, 20)                             # paper on both sides: not the outer edge of the next page
    ys = np.arange(y0 * k, y1 * k, 2)
    top, bottom = np.polyval(guess, y0) * k, np.polyval(guess, y1) * k
    best = (-1e9, 0., 0.)
    reach = .035 * light.shape[1]
    for a in np.arange(-reach, reach, 1.5):
        for b in np.arange(-reach, reach, 1.5):
            xs = np.linspace(top + a, bottom + b, len(ys))
            v = valley[ys.astype(int).clip(0, len(valley) - 1), xs.astype(int).clip(0, light.shape[1] - 1)].mean() - .02 * (abs(a) + abs(b))
            if v > best[0]:
                best = (float(v), a, b)
    if best[0] < 1.5:
        return guess
    return np.polyfit([y0, y1], [(top + best[1]) / k, (bottom + best[2]) / k], 1)


def _sides(lines: list[np.ndarray], im: np.ndarray):
    """The left and right edge of the page as x = a*y + b, the lines cut there, and how sure that is."""
    w = im.shape[1]
    near = .012 * w
    folds = [b for ln in lines for b in _bends(ln, .022 * w)]
    fold = None
    if len(folds) >= max(4, .25 * len(lines)):
        fit, n = _agree([(x, y) for x, y, _ in folds], 1.5 * near)
        if n >= max(4, .22 * len(lines)):
            fold = _fold_line(im, fit, min(ln[:, 1].mean() for ln in lines), max(ln[:, 1].mean() for ln in lines))
    if fold is not None:                                         # two pages: the bigger part is the page
        sides = [[ln[ln[:, 0] < np.polyval(fold, ln[:, 1])] for ln in lines],
                 [ln[ln[:, 0] > np.polyval(fold, ln[:, 1])] for ln in lines]]
        wide = [np.median([np.ptp(ln[:, 0]) if len(ln) else 0 for ln in s]) for s in sides]
        lines = [ln for ln in sides[int(wide[1] > wide[0])] if len(ln) > 8]
    out, agree = [], []
    for end in (0, -1):
        if fold is not None and end == (-1 if wide[0] >= wide[1] else 0):
            out.append(fold + [0, .005 * w * (1 if end == 0 else -1)])       # just before the fold
            agree.append(1.)
            continue
        pts = [(ln[end, 0], ln[end, 1]) for ln in lines]
        fit, n = _agree(pts, near)
        agree.append(n / max(1, len(pts)))
        if n < max(3, .3 * len(lines)):                          # the ends disagree: keep only what all lines have
            fit = np.array([0., np.percentile([p[0] for p in pts], 75 if end == 0 else 25)])
        out.append(fit)
    left, right = out
    cut = []
    for ln in lines:
        ln = ln[(ln[:, 0] >= np.polyval(left, ln[:, 1]) - 2) & (ln[:, 0] <= np.polyval(right, ln[:, 1]) + 2)]
        if len(ln) > 8 and np.ptp(ln[:, 0]) > .45 * np.polyval(right - left, ln[:, 1].mean()):
            cut.append(ln)
    # the grain of a wooden table gives lines too, but shaky ones
    mean = lambda y: np.convolve(np.pad(y, 7, "edge"), np.ones(15) / 15, "valid")
    shaky = np.mean([np.sqrt(np.mean((ln[:, 1] - mean(ln[:, 1])) ** 2)) for ln in cut]) if cut else 0
    sure = sum(np.ptp(ln[:, 0]) for ln in cut) / w * (.2 + sum(agree) / 2) / (.5 + shaky * LONG / max(im.shape[:2]))
    return left, right, cut, sure


# ---- the page, flat ------------------------------------------------------------------------------

def _cross(edge: np.ndarray, line: np.ndarray) -> tuple[float, float]:
    """Where an edge x = a*y + b meets the straight line through a printed line."""
    m, c = np.polyfit(line[:, 0], line[:, 1], 1)
    y = (m * edge[1] + c) / (1 - m * edge[0])
    return float(np.polyval(edge, y)), float(y)


def _flatten(im: np.ndarray, lines: list[np.ndarray], left: np.ndarray, right: np.ndarray) -> Page:
    lines = sorted(lines, key=lambda ln: np.median(ln[:, 1]))
    a, b, c, d = [_cross(e, ln) for ln in (lines[0], lines[-1]) for e in (left, right)]
    if min(b[0] - a[0], d[0] - c[0]) < 250 or min(c[1] - a[1], d[1] - b[1]) < 250:
        raise PageProblem("The page is too small in this photo. Please take the photo closer to the page.")
    # 1. perspective: the first and the last line level, the sides upright; 60% of the height for the lines
    top, bottom = .25 * H, .85 * H
    P = cv2.getPerspectiveTransform(np.float32([a, b, c, d]), np.float32([[0, top], [W, top], [0, bottom], [W, bottom]]))
    grid = np.linspace(0, W, 63)
    bent = np.full((len(lines), len(grid)), np.nan)
    for i, ln in enumerate(lines):
        q = cv2.perspectiveTransform(ln.reshape(-1, 1, 2).astype(np.float64), P)[:, 0]
        q = q[np.argsort(q[:, 0])]
        inside = (grid >= q[0, 0] - 40) & (grid <= q[-1, 0] + 40)
        bent[i, inside] = np.interp(grid[inside], q[:, 0], cv2.GaussianBlur(q[:, 1].reshape(-1, 1), (1, 9), 2).ravel())
    # 2. the curve of the paper: how far every line is from level, alike in neighbouring lines
    mid = np.nanmedian(bent, 1)
    off = bent - mid[:, None]
    for j in range(len(grid)):
        ok = np.isfinite(off[:, j])
        off[:, j] = np.interp(mid, mid[ok], off[ok, j]) if ok.any() else 0
    off = np.stack([np.median(np.pad(off, ((1, 1), (0, 0)), "edge")[i:i + 3], 0) for i in range(len(off))])
    off = cv2.GaussianBlur(off, (0, 0), sigmaX=.8, sigmaY=.8, borderType=cv2.BORDER_REPLICATE)
    n = np.round(np.concatenate([[0], np.cumsum(np.diff(mid) / np.median(np.diff(mid)))]), 2)
    even = _even(mid)

    # 3. output: from the top edge of the paper to the bottom edge
    full = lambda y: np.stack([np.interp(y, even, mid + off[:, j]) if len(y) else y for j in range(len(grid))], 1)
    gap = float(np.median(np.diff(even)))
    y0, y1 = _paper_ends(im, P, even, mid, off, grid, gap)
    ys = np.linspace(y0, y1, H)
    m = _row_map(ys, even, mid, off)
    big = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    inv = np.linalg.inv(P)
    xs = np.tile(np.linspace(0, W, W, dtype=np.float32), (H, 1))
    page = _sample(im, inv, xs, big)
    rows = (even - y0) * H / (y1 - y0)
    margin, slope, _ = _margin(page, rows)
    if margin and slope:                                         # upright; the paper left of it moves along
        lean = (np.arange(H, dtype=np.float32)[:, None] - H / 2) * slope
        put = max(margin, float((margin + lean).max()) if abs(slope) > .03 else 0)
        line = margin + lean                                     # where it is now, in every row
        moved = np.where(xs < put, xs + line - put, line + (xs - put) * (W - line) / (W - put))
        moved = np.where(moved < 6, line + 40 + put - xs, moved)  # not in the photo: the paper right of the line instead
        margin, xs = put, np.clip(moved, 0, W).astype(np.float32)
        page = _sample(im, inv, xs, big)
    if margin > .22 * W:
        raise PageProblem("A part of the page is outside the photo. Please take a new photo with the whole page in it.")
    page, keep = _clean_corners(page), _written_rows(page, rows)
    corners = cv2.perspectiveTransform(np.float32([[[0, y0], [W, y0], [W, y1], [0, y1]]]), inv)[0].tolist()
    _check_whole(corners, im.shape)
    return Page(Image.fromarray(_even_light(page)), keep, margin or LEFT_SPACE * W, bool(margin), len(keep), corners)


def _even(mid: np.ndarray) -> np.ndarray:
    """Heights of the lines on the flat page: evenly spaced, but a header line may stand further away."""
    gaps = np.diff(mid)
    g = np.median(gaps)
    steps = np.array([round(v / g) if abs(v / g - round(v / g)) < .13 and v / g > .5 else v / g for v in gaps])
    at = np.concatenate([[0], np.cumsum(steps)])
    a, b = np.polyfit(at, mid, 1)
    return a * at + b


def _row_map(ys, even, mid, off) -> np.ndarray:
    """For every height on the flat page: the height before, at every column of the grid."""
    base = np.interp(ys, even, mid)
    base = np.where(ys < even[0], ys - even[0] + mid[0], np.where(ys > even[-1], ys - even[-1] + mid[-1], base))
    return base[:, None] + np.stack([np.interp(ys, even, off[:, j]) for j in range(off.shape[1])], 1)


def _sample(im, inv, xs, ys) -> np.ndarray:
    z = inv[2, 0] * xs + inv[2, 1] * ys + inv[2, 2]
    mx = (inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]) / z
    my = (inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]) / z
    return cv2.remap(im, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def _paper_ends(im, P, even, mid, off, grid, gap) -> tuple[float, float]:
    """How far the paper goes above the first line and below the last one."""
    ys = np.arange(even[0] - 6 * gap, even[-1] + 6 * gap, gap / 16)
    big = cv2.resize(_row_map(ys, even, mid, off).astype(np.float32), (310, len(ys)))
    small = _sample(im, np.linalg.inv(P), np.tile(np.linspace(0, W, 310, dtype=np.float32), (len(ys), 1)), big)
    lab = cv2.cvtColor(cv2.medianBlur(small, 5), cv2.COLOR_RGB2LAB).astype(np.float32)[:, 2:-2]
    ends = []
    for side, edge in ((-1, even[0]), (1, even[-1])):
        i = int(np.searchsorted(ys, edge))
        near = lab[i:i + 48] if side < 0 else lab[i - 48:i]
        col = cv2.GaussianBlur(np.median(near, 0)[None], (41, 1), 0)[0]       # the paper there, from left to right
        run, last, bad = i, i, 0
        while 0 < run < len(ys) - 1 and bad < 5:
            run += side
            diff = lab[run] - col
            ok = (diff[:, 0] > -.26 * col[:, 0]) & (abs(diff[:, 1:]).max(1) < 13)
            if ok.mean() > .985:
                last, bad = run, 0
            else:
                bad += 1
        ends.append(float(ys[last]) - side * .06 * gap)
    return ends[0], ends[1]


def _margin(page: np.ndarray, rows: np.ndarray) -> tuple[float, float, float]:
    """(x of the margin line at half height, how much it leans, how clear it is), zeros without one."""
    small = cv2.resize(page, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    red = lab[:, :, 1] - cv2.blur(lab[:, :, 1], (31, 1))
    dark = cv2.blur(lab[:, :, 0], (31, 1)) - lab[:, :, 0]
    s = np.clip(red, 0, 6) + .5 * np.clip(dark, 0, 8)
    y0, y1 = int(rows[0] / 4), int(rows[-1] / 4)
    s, w = s[y0:y1], W // 4
    s = np.minimum(s, 6)
    ys = np.arange(len(s)) + y0 - H / 8
    best = (0., 0, 0.)
    for slope in np.linspace(-.12, .12, 97):
        shift = (ys * slope)
        xs = np.arange(int(.03 * w), int(.36 * w))
        p = cv2.remap(s, (xs[None] + shift[:, None]).astype(np.float32), np.tile(np.arange(len(s), dtype=np.float32)[:, None], (1, len(xs))), cv2.INTER_LINEAR)
        parts = np.stack([q.mean(0) for q in np.array_split(p, 8)])
        score = np.sort(parts, 0)[2]                             # it must show nearly all the way down
        score = cv2.GaussianBlur(score[None], (5, 1), 0)[0]
        i = int(score.argmax())
        clear = score[i] / (np.median(score) + .25)
        if score[i] > best[0] and score[i] > .8 and clear > 2.2:
            best = (float(score[i]), int(xs[i]), float(slope))
    return best[1] * 4., best[2], best[0]


def _written_rows(page: np.ndarray, rows: np.ndarray) -> list[float]:
    """The lines to write on: not the coloured line under the header, nor the one at the bottom."""
    lab = cv2.cvtColor(cv2.resize(page, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    red = []
    for y in rows:
        c = int(y / 2)
        band = lab[max(0, c - 8):c + 9, int(.3 * W / 2):int(.9 * W / 2)]
        paper = np.concatenate([lab[max(0, c - 22):max(1, c - 14), int(.3 * W / 2):int(.9 * W / 2)],
                                lab[c + 14:c + 22, int(.3 * W / 2):int(.9 * W / 2)]])
        red.append(float((band - np.median(paper, (0, 1)))[:, :, 1].max(0).mean()) if len(band) and len(paper) else 0.)
    red, usual = np.array(red), np.median(red)
    keep = [float(y) for y, r in zip(rows, red) if r < usual + 3 and .02 * H < y < .985 * H]
    gap = np.median(np.diff(rows))
    ends = [y for y, r in zip(rows, red) if r >= usual + 3 and y < rows[len(rows) // 2]]
    if ends:                                                     # nothing above the header line either
        keep = [y for y in keep if y > max(ends)]
    return [y for y in keep if y < H - .5 * gap]


def _clean_corners(page: np.ndarray) -> np.ndarray:
    """Bits of the table that show at a round corner become paper."""
    small = cv2.resize(page, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    light = cv2.GaussianBlur(small, (0, 0), 1).min(2).astype(np.float32)
    dark = np.zeros(light.shape, np.uint8)
    qh, qw = light.shape[0] // 10, light.shape[1] // 4
    for part in (np.s_[:qh, :qw], np.s_[:qh, -qw:], np.s_[-qh:, :qw], np.s_[-qh:, -qw:]):
        dark[part] = light[part] < .72 * np.median(light[part])
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    h, w = dark.shape
    mask = np.zeros_like(dark)
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        corner = (x <= 1 or x + cw >= w - 1) and (y <= 1 or y + ch >= h - 1)
        if corner and area > 3 and cw < .3 * w and ch < .1 * h:
            mask[lab == i] = 1
    if not mask.any():
        return page
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    fill = cv2.resize(cv2.inpaint(small, mask, 5, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(cv2.resize(mask.astype(np.float32), (W, H)), (0, 0), 5)[:, :, None]
    return np.clip(page * (1 - soft) + fill * soft, 0, 255).astype(np.uint8)


def _even_light(page: np.ndarray) -> np.ndarray:
    """No shadows, white balance half way to white: still that paper, but as if scanned."""
    small = cv2.resize(page, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    bg = np.stack([cv2.GaussianBlur(cv2.medianBlur(c, 41), (0, 0), 9) for c in cv2.split(small)], 2)
    bg = cv2.resize(bg, (W, H)).astype(np.float32)
    colour = np.median(bg[::37, ::37].reshape(-1, 3), 0)
    colour = .45 * colour / colour.max() * 243 + .55 * np.array([243, 243, 245])
    return np.clip(page / np.maximum(bg, 12) * colour, 0, 255).astype(np.uint8)


def _shape(q: np.ndarray) -> float:
    """Width / height of a page with these corners, clockwise from the top left."""
    side = lambda a, b: np.linalg.norm(q[a] - q[b])
    return float((side(0, 1) + side(3, 2)) / (side(0, 3) + side(1, 2)))


def _check_whole(corners: list, shape) -> None:
    h, w = shape[:2]
    if any(x < -.05 * w or x > 1.05 * w or y < -.05 * h or y > 1.05 * h for x, y in corners):
        raise PageProblem("A part of the page is outside the photo. Please take a new photo with the whole page in it.")
    if _shape(np.float32(corners)) > 1.15:                       # a strip of a page; pages are .6 to .8, seen from below up to 1
        raise PageProblem(NO_PAGE)


# ---- a page without lines ------------------------------------------------------------------------

def _plain(im: np.ndarray) -> Page:
    """The sheet is the big bright thing in the photo; writing goes on straight lines nobody sees."""
    k, sheet = 700 / max(im.shape[:2]), _bright_sheet(im)
    h, w = round(im.shape[0] * k), round(im.shape[1] * k)
    quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if sheet is not None:
        big = max(cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        for eps in np.linspace(.01, .12, 23):
            q = cv2.approxPolyDP(big, eps * cv2.arcLength(big, True), True)[:, 0]
            if len(q) <= 4:
                break
        if len(q) != 4:
            q = cv2.boxPoints(cv2.minAreaRect(big))
        q = np.float32(q)
        order = np.argsort(np.arctan2(*(q - q.mean(0)).T[::-1]))
        quad = q[order]                                          # clockwise from the top left
    if np.linalg.norm(quad[1] - quad[0]) > np.linalg.norm(quad[3] - quad[0]) * 1.1:
        quad = np.roll(quad, 1, 0)                               # a sheet lying on its side
    if not .45 < _shape(quad) < 1:
        raise PageProblem(NO_PAGE)
    inner = quad + (quad.mean(0) - quad) * .012
    P = cv2.getPerspectiveTransform(inner / np.float32(k), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    page = cv2.warpPerspective(im, P, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    rows = [float(y) for y in range(330, H - 180, 100)]
    return Page(Image.fromarray(_even_light(page)), rows, LEFT_SPACE * W, False, 0, (inner / k).tolist())
