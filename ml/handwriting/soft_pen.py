"""The gentler blue pen: join Eruku's broken strokes first, then trace, and never change a letter.

Seen close up, Eruku's strokes are rows of small dots and the loop of an "e" is one or two pixels wide.
trace.py blurs in all directions to connect the dots, which also closes the loops ("e" -> "c").
Here the ink is smoothed only ALONG the stroke, in the direction that fits best at every point:
dots and faint places grow together, loops stay open. Then one thin pen goes over it.

Every word is traced with a few settings. The one kept is easy to read as the known word AND close to
Eruku's own ink (nothing left out, nothing added). The known word also says which dots and marks there may be:
any other loose bit is part of a broken letter, so it counts as a fault and is tied to its letter.
Limits: a fixed number of settings, a fixed number of thinning passes, and TIME_LIMIT for all tracing.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as TooSlow
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ml.generate.postprocess import remove_trailing_specks
from ml.handwriting.lines import drop_specks
from ml.handwriting.trace import (H, PAD, ROW, S, TracedWord, _dots, _drop_small, _graph, _join, _paths, _pieces,
                                  _prune, _smooth, show, thin, word_cuts)

TIME_LIMIT = 180            # seconds for tracing one sheet (12 lines take a few seconds)
ANGLES = 16
WIDTH = 8.6                 # of the pen, in px at S x
BRIDGE, BARE = 11, .08      # a link this short (px at 64) with less ink than this under it is no stroke
SPECK = 3.5                 # a dot closer than this to a stroke belongs to it (i-dots and full stops are set aside before)
LOOSE = .8                  # of every loose bit the known word cannot have (no letter has a dot below it)
TIE = 9                     # px at 64: a loose bit nearer than this to a letter is tied to it
BROKEN = .03                # and of every separate piece the word is in
LEFT_OUT, ADDED = 5.0, 6.0  # weight of strokes left out and added against "easy to read"


@dataclass(frozen=True)
class Setting:
    along: float            # how far ink is smoothed along the stroke (px at 64)
    across: float           # and across it
    sides: float            # how much ink at both sides counts against a stroke: opens small loops
    least: float            # weakest stroke that is still drawn
    reach: float = 3        # how far a loose end may be joined (px at 64)
    limit: float = 5        # highest cost of a join
    even: bool = False      # faint strokes are made as dark as their neighbours first
    paper: float = .13      # less ink than this is paper: two letters side by side are not joined over it


SETTINGS = [Setting(1.4, .5, .5, .12), Setting(1.4, .5, .8, .06), Setting(1.0, .45, .5, .2),
            Setting(1.4, .5, .5, .12, paper=0), Setting(1.0, .45, .8, .08, paper=0),           # for pale writing
            Setting(1.4, .5, .8, .06, paper=0),
            Setting(1.4, .5, .5, .12, even=True, paper=0), Setting(1.4, .5, .8, .06, even=True, paper=0)]


def _ink(line: np.ndarray) -> np.ndarray:
    """0..1 ink of one line, S x as large."""
    a = np.clip(245 - line.astype(np.float32), 0, None)
    a[:, :6] = 0
    dark = a[a > 30]
    if len(dark) < 10:
        return np.zeros((line.shape[0] * S, line.shape[1] * S), np.float32)
    a = np.clip(a / np.percentile(dark, 70), 0, 1)
    return np.clip(cv2.resize(a, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC), 0, 1)


def _even(ink: np.ndarray) -> np.ndarray:
    """Faint strokes as dark as the strokes around them."""
    near = cv2.dilate(cv2.GaussianBlur(ink, (0, 0), .5 * S), np.ones((6 * S + 1, 6 * S + 1), np.uint8))
    return np.clip(ink / np.clip(cv2.GaussianBlur(near, (0, 0), 3 * S), .35, 1), 0, 1) * (ink > .03)


def _kernel(st: Setting, angle: float) -> np.ndarray:
    r = int(3 * max(st.along, 2.2 * st.across) * S) + 1
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    u, v = x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)

    def bar(width):
        k = np.exp(-.5 * (u / (st.along * S)) ** 2 - .5 * (v / (width * S)) ** 2)
        return k / k.sum()

    return bar(st.across) - st.sides * bar(2.2 * st.across)


def strokes(ink: np.ndarray, st: Setting) -> np.ndarray:
    """How much every point lies on a stroke, whatever its direction."""
    out = np.full(ink.shape, -1, np.float32)
    for i in range(ANGLES):
        out = np.maximum(out, cv2.filter2D(ink, -1, _kernel(st, np.pi * i / ANGLES)))
    return out


def _cut_bridges(sk: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Remove short links between the middles of two strokes with no ink under them: two letters side by side.

    A mended break is not touched: there the link runs from the end of a stroke, so it is part of a longer path.
    """
    nb, ink = _graph(sk), cv2.GaussianBlur(ink, (0, 0), .3 * S)
    out = sk.copy()
    for path in _paths(nb):
        if len(path) <= BRIDGE * S and len(nb[path[0]]) > 2 and len(nb[path[-1]]) > 2 and path[0] != path[-1]:
            for p in path[1:-1]:
                if ink[p] < BARE:                                # only the empty part: the bar of a "t" stays
                    out[p] = False
    return _prune(out, 4)


def _draw(canvas: np.ndarray, path: list, rng) -> None:
    q0 = np.array(path, float)
    q = q0
    if len(q0) > 5:
        q = _smooth(q0, 3.0)
        q[0], q[-1] = q0[0], q0[-1]
        for z in range(1, min(8, len(q0) // 2)):                 # keep the ends where they are
            f = z / 8
            q[z] = q[z] * f + (1 - f) * q0[z]
            q[-1 - z] = q[-1 - z] * f + (1 - f) * q0[-1 - z]
    press = np.clip(np.cumsum(rng.normal(0, .03, len(q))), -.15, .15)
    pts = (q[:, ::-1] * 16).astype(int).tolist()
    for a, b, p in zip(pts, pts[1:], press):
        cv2.line(canvas, a, b, 1.0, max(2, round(WIDTH * (1 + p))), cv2.LINE_AA, 4)


def trace_line(line: np.ndarray, st: Setting, seed: int = 1) -> np.ndarray:
    """One line of Eruku -> 0..1 pen ink, S x as large."""
    rng, ink = np.random.default_rng(seed), _ink(line)
    canvas = np.zeros(ink.shape, np.float32)
    if not ink.any():
        return canvas
    raw = ink
    if st.even:
        ink = _even(ink)
    r = strokes(ink, st)
    m = _drop_small((r > st.least) & (cv2.GaussianBlur(ink, (0, 0), .4 * S) > st.paper), 40)
    sk = _join(_prune(thin(m), 9), np.clip(r, 0, 1), st.reach, st.limit)
    sk = _cut_bridges(sk, raw)
    lab, dots = _dots(m)
    for c, (cx, cy) in dots:                                     # a dot thins to a point: draw it as a dot
        own = sk & (lab == c)
        if own.sum() > 16:
            continue
        rest = np.argwhere(sk & ~own)
        far = np.hypot(*(rest - (cy, cx)).T) if len(rest) else np.array([np.inf])
        if far.min() < SPECK * S:                                # the faint part of a stroke: belongs to it
            y, x = (int(v) for v in rest[far.argmin()])
            im = sk.astype(np.uint8)
            cv2.line(im, (int(cx), int(cy)), (x, y), 1, 1)
            sk = im > 0
        else:
            cv2.circle(canvas, (int(cx * 16), int(cy * 16)), int(4.4 * 16), 1.0, -1, cv2.LINE_AA, 4)
    for path in _paths(_graph(thin(sk))):
        _draw(canvas, path, rng)
    out = np.clip(cv2.GaussianBlur(canvas, (0, 0), .9), 0, 1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, out.shape).astype(np.float32), (0, 0), 5 * S)
    return out * np.clip(.88 + .06 * tex / tex.std(), .6, 1)


def trace_all(sheet: np.ndarray, settings: list[Setting] = SETTINGS, workers: int = 4,
              limit: float = TIME_LIMIT, work=trace_line) -> list[np.ndarray]:
    """The sheet traced once per setting. Raises ValueError after `limit` seconds instead of hanging."""
    rows = sheet.shape[0] // ROW
    pool, end = ProcessPoolExecutor(workers), time.monotonic() + limit
    try:
        jobs = [[pool.submit(work, sheet[r * ROW:r * ROW + H], st) for r in range(rows)] for st in settings]
        out = []
        for line_jobs in jobs:
            big = np.zeros((sheet.shape[0] * S, sheet.shape[1] * S), np.float32)
            for r, job in enumerate(line_jobs):
                big[r * ROW * S:(r * ROW + H) * S] = job.result(timeout=max(.01, end - time.monotonic()))
            out.append(big)
        return out
    except TooSlow:
        for p in list((pool._processes or {}).values()):         # a stuck worker would keep Python from ending
            p.terminate()
        raise ValueError(f"tracing took longer than {limit:.0f} seconds") from None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def line_sheet(images: list[Image.Image], texts: list[str]) -> np.ndarray:
    """Eruku's lines under each other. Marks after the last word go, a full stop there stays."""
    out = np.full((ROW * len(images), max(i.width for i in images) + 2 * PAD), 255, np.uint8)
    for k, (im, text) in enumerate(zip(images, texts)):
        im = drop_specks(im, text)
        a = np.array((im if text.endswith(".") else remove_trailing_specks(im, text)).convert("L"))[:H]
        out[k * ROW:k * ROW + a.shape[0], PAD:PAD + a.shape[1]] = a
    return out


def _small_marks(word: np.ndarray, dark: int) -> tuple[list[tuple], list[tuple]]:
    """(x, y, width, height, darkness) of the letters' pieces and of the small separate marks of a word."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((word < dark).astype(np.uint8), connectivity=8)
    big, small = [], []
    for c in range(1, n):
        x, y, w, h, area = (int(v) for v in st[c])
        one = (x, y, w, h, int((255 - word[lab == c].astype(int)).sum()))
        if h > 6 or w > 12:                                      # two full stops may touch
            big.append(one)
        elif area >= 2:
            small.append(one)
    return big, small


def full_stop(word: np.ndarray) -> tuple[int, int, int] | None:
    """(x, y, first column) of the full stop at the end of a word of Eruku's line; Eruku may write it twice."""
    best = []
    for dark in (215, 190, 165):                                 # a pale edge can tie the stop to the last letter
        big, small = _small_marks(word, dark)
        if not big:
            continue
        end = max(x + w for x, _, w, _, _ in big)
        mid = np.median([y + h / 2 for _, y, _, h, _ in big])
        dots = sorted(m for m in small if m[0] >= end and m[1] > mid)
        if len(dots) > len(best):
            best = dots
    if not best:
        return None
    x, y, w, h, _ = best[0]
    return x + min(3, w) // 2, y + h // 2, x - 1


def i_dots(word: np.ndarray, text: str) -> list[tuple[int, int, int, int]]:
    """Box of the dots above i and j: small marks high above the letters, never more than the word has i's."""
    want = sum(c in "ij" for c in text)
    big, small = _small_marks(word, 225)
    if not want or not big:
        return []
    low = max(y + h for _, y, _, h, _ in big if h <= 1.6 * np.median([b[3] for b in big]))
    mid = low - .55 * np.median([b[3] for b in big])
    under = [m for m in small if m[1] + m[3] <= mid and m[4] > 150
             and any(x - 4 <= m[0] <= x + w + 4 and y + h > m[1] + m[3] + 3 for x, y, w, h, _ in big)]
    return [m[:4] for m in sorted(under, key=lambda m: -m[4])[:want]]


def set_dots_aside(sheet: np.ndarray, texts: list[str]) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """The sheet without full stops and i-dots, and where they were: they are never joined and never lost."""
    sheet, dots = sheet.copy(), []
    for r, text in enumerate(texts):
        line = sheet[r * ROW:r * ROW + H]
        cuts = word_cuts(line, text)
        for a, b, w in zip(cuts, cuts[1:], text.split()):
            stop = full_stop(line[:, a:b]) if w.endswith(".") else None
            if stop:
                dots.append((r, a + stop[0], stop[1]))
                line[:, a + stop[2]:b] = 255
            for x, y, dw, dh in i_dots(line[:, a:b], w):
                dots.append((r, a + x + dw // 2, y + dh // 2))
                line[max(0, y - 1):y + dh + 1, a + max(0, x - 1):a + x + dw + 1] = 255
    return sheet, dots


def loose_bits(pen: np.ndarray, word: str) -> tuple[np.ndarray, list[int]]:
    """Label picture, and the small pieces that the known word does not explain by an i-dot or a mark."""
    n, lab, st, ce = cv2.connectedComponentsWithStats((pen > .37).astype(np.uint8), connectivity=8)
    size = np.maximum(st[:, 2], st[:, 3])
    letters = [c for c in range(1, n) if st[c, 3] > 6.5 * S]
    if not letters:
        return lab, []
    small = [c for c in range(1, n) if c not in letters and size[c] <= 6.5 * S]
    top = np.median([st[c, 1] for c in letters])
    height = np.median([st[c, 3] for c in letters])
    high = sorted((c for c in small if ce[c][1] < top + .3 * height), key=lambda c: ce[c][1])
    high = high[:sum(word.count(m) for m in "ij'\"!?:;%")]
    rest = sorted((c for c in small if c not in high), key=lambda c: -ce[c][0])
    marks = sum(word.count(m) for m in ".,:;!?%-/")              # the marks inside and at the end of the word
    return lab, rest[marks:] if marks else rest


def tie(pen: np.ndarray, word: str) -> np.ndarray:
    """Tie every loose bit to the letter next to it: the known word says it must be part of one."""
    lab, loose = loose_bits(pen, word)
    out = pen.copy()
    for c in loose:
        bit = np.argwhere(lab == c)
        near = np.argwhere(cv2.dilate((lab == c).astype(np.uint8), np.ones((2 * TIE * S + 1,) * 2, np.uint8)) * (lab > 0)
                           * (lab != c))
        if not len(near):
            continue
        mid = bit.mean(0)
        far = np.hypot(*((near - mid) * (.6, 1)).T)              # a leg of an "n" or "m" is above, not beside
        y, x = near[far.argmin()]
        cv2.line(out, (int(mid[1]), int(mid[0])), (int(x), int(y)), .92, round(WIDTH), cv2.LINE_AA)
    return out


def unlike(pen: np.ndarray, ink: np.ndarray) -> float:
    """0 = the pen covers Eruku's ink and nothing else; grows with every stroke left out or added."""
    left_out = float((ink * (cv2.dilate(pen, np.ones((2 * S + 1, 2 * S + 1), np.uint8)) < .4)).sum() / max(ink.sum(), 1))
    mid = cv2.erode(pen, np.ones((3, 3), np.uint8))              # the middle of the strokes must lie on ink
    added = float((mid * (cv2.GaussianBlur(_even(ink), (0, 0), .5 * S) < .3)).sum() / max(mid.sum(), 1))
    return LEFT_OUT * left_out + ADDED * added


def trace_words(images: list[Image.Image], texts: list[str], reader) -> list[list[TracedWord]]:
    """Eruku's lines -> the best tracing of every word, line by line."""
    whole = line_sheet(images, texts)
    sheet, dots = set_dots_aside(whole, texts)
    inks = trace_all(sheet)
    for r, x, y in dots:
        for ink in inks:
            cv2.circle(ink, (x * S, (r * ROW + y) * S), round(4.6), .9, -1, cv2.LINE_AA)
    where, crops, labels, cands, far = [], [], [], [], []
    for r, text in enumerate(texts):
        line = whole[r * ROW:r * ROW + H]
        cuts, eruku = word_cuts(line, text), _ink(line)
        for a, b, w in zip(cuts, cuts[1:], text.split()):
            cand = [ink[r * ROW * S:(r * ROW + H) * S, a * S:b * S] for ink in inks]
            where.append((r, w))
            cands.append(cand)
            far.append([unlike(c, eruku[:, a * S:b * S]) + BROKEN * _pieces(c) + LOOSE * len(loose_bits(c, w)[1])
                        for c in cand])
            for c in cand:
                xs = np.flatnonzero((c > .37).any(0))
                crops.append(show(c[:, max(0, xs[0] - 24):xs[-1] + 24] if len(xs) else c))
                labels.append(w)
    seen = np.asarray(reader.surprise(crops, labels)).reshape(-1, len(inks))
    out: list[list[TracedWord]] = [[] for _ in texts]
    for (r, w), cand, read, off in zip(where, cands, seen, np.array(far)):
        k = int((read + off).argmin())
        out[r].append(TracedWord(w, tie(cand[k], w), r, k, float(read[k])))
    return out
