"""Blue pen: go over Eruku's writing with one thin pen, like a child tracing the teacher's letters.

Eruku's strokes are grey, blurry, uneven and sometimes broken. Here every stroke is reduced to the line
through its middle, small gaps are joined in the direction the pen was moving, and the path is drawn again
with one thin pen. How far to join differs from word to word (an open "c" must stay open, a broken "o" must
close), so every word is traced in several ways and, because the text is known, the best one is kept.

    sheet  = line_sheet(images, texts)        Eruku's lines, one per row of ROW px
    inks   = trace_all(sheet)                 the sheet traced once per setting
    lines  = pick_words(sheet, texts, inks, reader)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ml.generate.postprocess import remove_trailing_specks
from ml.handwriting.lines import drop_specks

S = 4                       # traced at 4 x Eruku's 64-px lines
H = 64
ROW = 78                    # one line per ROW px of the sheet
PAD = 12                    # white left of every line
PAPER, PEN = np.array([250, 249, 246.0]), np.array([34, 62, 150.0])     # what the reading model is shown


@dataclass(frozen=True)
class Setting:
    reach: float            # how far a loose end may be joined (px at 64)
    limit: float            # highest cost of a join (distance x how much the pen has to turn)
    ink: float              # how dark counts as ink
    contrast: float         # and how much darker than its surroundings


SETTINGS = [Setting(3, 5, .17, .85), Setting(6, 9, .17, .85), Setting(8, 12, .17, .85), Setting(6, 9, .10, .8),
            Setting(6, 9, .25, .9), Setting(4, 7, .12, 1.0), Setting(2, 3, .22, .95), Setting(2, 3, .30, .85)]


# ---- thinning and paths -----------------------------------------------------------------------

def _blur(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), s, borderType=cv2.BORDER_REPLICATE)


def _smooth(path: np.ndarray, s: float) -> np.ndarray:
    r = int(3 * s)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
    q = np.pad(path, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(q[:, c], k / k.sum(), "valid") for c in range(2)], 1)


def _drop_small(m: np.ndarray, area: int) -> np.ndarray:
    _, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = st[:, 4] >= area
    keep[0] = False
    return keep[lab]


def thin(m: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: strokes become one pixel wide."""
    a = np.pad(m, 1).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(a, d, (0, 1)) for d in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            b = sum(p)
            t = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            c = ((p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0) if step == 0
                 else (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0))
            d = (a == 1) & (b >= 2) & (b <= 6) & (t == 1) & c
            if d.any():
                a[d] = 0
                changed = True
        if not changed:
            return a[1:-1, 1:-1].astype(bool)


def _graph(sk: np.ndarray) -> dict:
    pts = set(map(tuple, np.argwhere(sk).tolist()))
    out = {}
    for y, x in pts:
        near = [(y + i, x + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i or j) and (y + i, x + j) in pts]
        # a diagonal neighbour that is also reached straight is not a branch
        out[(y, x)] = [q for q in near if not (q[0] != y and q[1] != x and ((y, q[1]) in pts or (q[0], x) in pts))]
    return out


def _paths(nb: dict) -> list[list[tuple]]:
    used, out = set(), []

    def walk(p, q):
        path = [p, q]
        used.add(frozenset((p, q)))
        while len(nb[path[-1]]) == 2:
            nxt = [x for x in nb[path[-1]] if frozenset((path[-1], x)) not in used]
            if not nxt:
                break
            used.add(frozenset((path[-1], nxt[0])))
            path.append(nxt[0])
        return path

    for closed in (False, True):
        for p in sorted(nb):
            if closed or len(nb[p]) != 2:
                out += [walk(p, q) for q in nb[p] if frozenset((p, q)) not in used]
    return out


def _prune(sk: np.ndarray, shortest: int) -> np.ndarray:
    """Remove the little side hairs thinning leaves."""
    nb = _graph(sk)
    for path in _paths(nb):
        deg = [len(nb[path[0]]), len(nb[path[-1]])]
        if min(deg) == 1 and max(deg) > 2 and len(path) < shortest:
            for p in path:
                if len(nb[p]) <= 2:
                    sk[p] = False
    return thin(sk)


# ---- joining gaps -----------------------------------------------------------------------------

def _loose_ends(nb: dict, reach: float) -> list[tuple]:
    """(point, direction the pen was moving, points of the same stroke nearby, short stroke?)"""
    ends = []
    for e in [p for p in nb if len(nb[p]) == 1]:
        w = [e]
        while len(w) < 14:
            nxt = [x for x in nb[w[-1]] if x not in w]
            if not nxt:
                break
            w.append(nxt[0])
        d = np.array(e, float) - np.array(w[-1])
        d /= np.linalg.norm(d) + 1e-6
        seen, queue = {e: 0}, [e]
        for c in queue:
            if seen[c] > reach * S * 1.6:
                continue
            for x in nb[c]:
                if x not in seen:
                    seen[x] = seen[c] + 1
                    queue.append(x)
        ends.append((np.array(e, float), d, seen, len(w) < 10))
    return ends


def _join(sk: np.ndarray, ink: np.ndarray, reach: float, limit: float) -> np.ndarray:
    nb = _graph(sk)
    pts = np.argwhere(sk).astype(float)
    ends = _loose_ends(nb, reach)
    at = {tuple(e.astype(int)): (d, short) for e, d, _, short in ends}
    cand = []
    for i, (e, d, seen, short) in enumerate(ends):
        v = pts - e
        dist = np.hypot(v[:, 0], v[:, 1])
        for k in np.where((dist < reach * S) & (dist > 1))[0]:
            t = tuple(pts[k].astype(int))
            if t in seen:
                continue
            z = v[k] / dist[k]
            c = dist[k] / S * (1 + (0.6 if short else 1.6 * (1 - z @ d)))
            if t in at:                                          # two loose ends facing each other
                dd, s = at[t]
                c *= .75 * (1 + (0.3 if s else .8 * (1 + z @ dd)))
            q = np.linspace(e, pts[k], int(dist[k]) + 1).astype(int)
            c *= 1.25 - .5 * min(1, ink[q[:, 0], q[:, 1]].min() / .15)       # faint ink in between helps
            cand.append((c, i, t))
    im, used = sk.astype(np.uint8), set()
    for c, i, t in sorted(cand):
        if c > limit:
            break
        e = tuple(ends[i][0].astype(int))
        if e in used or t in used:
            continue
        used.add(e)
        if t in at:
            used.add(t)
        n = np.hypot(t[0] - e[0], t[1] - e[1])                   # a curve that leaves in the pen's direction
        p0, p3 = np.array(e, float), np.array(t, float)
        p1 = p0 + ends[i][1] * n * .35 * (0 if ends[i][3] else 1)
        p2 = p3 + (at[t][0] * n * .35 if t in at and not at[t][1] else 0)
        u = np.linspace(0, 1, 30)[:, None]
        b = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u * u * p2 + u ** 3 * p3
        cv2.polylines(im, [b[:, ::-1].round().astype(np.int32)], False, 1, 1)
    return _prune(thin(cv2.dilate(im, np.ones((3, 3), np.uint8)) > 0), 9)


# ---- tracing ----------------------------------------------------------------------------------

def line_sheet(images: list[Image.Image], texts: list[str]) -> np.ndarray:
    """Eruku's lines under each other, without the extra marks it often leaves at the ends."""
    out = np.full((ROW * len(images), max(i.width for i in images) + 2 * PAD), 255, np.uint8)
    for k, (im, text) in enumerate(zip(images, texts)):
        a = np.array(remove_trailing_specks(drop_specks(im, text), text).convert("L"))[:H]
        out[k * ROW:k * ROW + a.shape[0], PAD:PAD + a.shape[1]] = a
    return out


def _dots(m: np.ndarray) -> tuple[np.ndarray, list]:
    """Small round pieces of ink: label picture and [(label, centre)]."""
    n, lab, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return lab, [(c, ce[c]) for c in range(1, n) if max(st[c, 2], st[c, 3]) <= 9 * S]


def trace_sheet(sheet: np.ndarray, st: Setting) -> np.ndarray:
    """0..1 pen ink, S x the size of the sheet."""
    rng = np.random.default_rng(1)
    canvas = np.zeros((sheet.shape[0] * S, sheet.shape[1] * S), np.float32)
    for r in range(sheet.shape[0] // ROW):
        y0 = r * ROW
        a = 255 - sheet[y0:y0 + H].astype(float)
        a[:, :6] = 0
        a = np.clip(a - 8, 0, None)
        if (a > 20).sum() < 10:
            continue
        a /= np.percentile(a[a > 20], 85)
        ink = _blur(cv2.resize(a.astype(np.float32), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC), .8 * S)
        m = _drop_small((ink > st.ink) & (ink > _blur(ink, 2.2 * S) * st.contrast), 22)
        lab, dots = _dots(m)
        sk = _prune(thin(m), 11)
        sk = _join(sk, ink, st.reach, st.limit)
        for c, (cx, cy) in dots:                                 # a dot thins to a point: draw it as a dot
            if (sk & (lab == c)).sum() <= 16:
                cv2.circle(canvas, (int(cx * 16), int((cy + y0 * S) * 16)), int(4.6 * 16), 1.0, -1, cv2.LINE_AA, 4)
        for path in _paths(_graph(sk)):
            q0 = np.array(path, float)
            q = q0
            if len(q0) > 5:
                q = _smooth(q0, 3.0)
                q[0], q[-1] = q0[0], q0[-1]
                for z in range(1, min(8, len(q0) // 2)):         # keep the ends where they are
                    f = z / 8
                    q[z] = q[z] * f + (1 - f) * q0[z]
                    q[-1 - z] = q[-1 - z] * f + (1 - f) * q0[-1 - z]
            press = np.clip(np.cumsum(rng.normal(0, .03, len(q))), -.18, .18)      # the hand's pressure
            for i in range(len(q) - 1):
                p, n = ((int(v[1] * 16), int((v[0] + y0 * S) * 16)) for v in q[i:i + 2])
                cv2.line(canvas, p, n, 1.0, max(2, round(7.6 * (1 + press[i]))), cv2.LINE_AA, 4)
    out = np.clip(_blur(canvas, .9), 0, 1)
    tex = _blur(rng.normal(0, 1, out.shape), 5 * S)
    return out * np.clip(.86 + .07 * tex / tex.std(), .6, 1)


def trace_all(sheet: np.ndarray, settings: list[Setting] = SETTINGS, workers: int = 4) -> list[np.ndarray]:
    with ProcessPoolExecutor(min(workers, len(settings))) as pool:
        return list(pool.map(trace_sheet, [sheet] * len(settings), settings))


# ---- choosing, word by word -------------------------------------------------------------------

def word_cuts(line: np.ndarray, text: str) -> list[int]:
    """x between the words of one 64-px line: its widest gaps, one fewer than there are words."""
    n = len(text.split())
    xs = np.flatnonzero((255 - line[:, 8:].astype(int) > 45).any(0)) + 8
    gaps = sorted([(int(b - a), int(a + b) // 2) for a, b in zip(xs, xs[1:]) if b - a > 4], reverse=True)
    if len(gaps) < n - 1:
        raise ValueError(f"only {len(gaps) + 1} words found in: {text}")
    return [0, *sorted(g[1] for g in gaps[:n - 1]), line.shape[1]]


def _pieces(ink: np.ndarray) -> int:
    return cv2.connectedComponents((ink > .37).astype(np.uint8), connectivity=8)[0] - 1


class WordReader:
    """TrOCR, asked how likely the KNOWN word is, instead of what it reads."""
    MODEL = "microsoft/trocr-large-handwritten"

    def __init__(self, device: str | None = None, local_only: bool = False):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.half = self.dev != "cpu"
        self.proc = TrOCRProcessor.from_pretrained(self.MODEL, local_files_only=local_only)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.MODEL, local_files_only=local_only,
            torch_dtype=torch.float16 if self.half else torch.float32).to(self.dev).eval()

    def _pixels(self, images):
        px = self.proc(images=images, return_tensors="pt").pixel_values
        return (px.half() if self.half else px).to(self.dev)

    def surprise(self, images: list[Image.Image], texts: list[str], batch: int = 24) -> np.ndarray:
        """Mean surprise per token; 0 = certainly this text."""
        torch, tok, out = self.torch, self.proc.tokenizer, []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                y = tok(texts[i:i + batch], padding=True, return_tensors="pt").input_ids[:, 1:]
                d = torch.cat([torch.full((len(y), 1), 2), y[:, :-1]], 1).to(self.dev)
                lp = self.model(pixel_values=self._pixels(images[i:i + batch]),
                                decoder_input_ids=d).logits.float().log_softmax(-1).cpu()
                k = (y != tok.pad_token_id).float()
                out += ((-lp.gather(2, y[..., None])[..., 0] * k).sum(1) / k.sum(1)).tolist()
        return np.array(out)

    def read(self, image: Image.Image) -> str:
        with self.torch.inference_mode():
            ids = self.model.generate(self._pixels([image.convert("RGB")]), max_new_tokens=96)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def show(ink: np.ndarray) -> Image.Image:
    """Pen ink as a colour picture on paper."""
    a = ink[..., None]
    return Image.fromarray((PAPER * (1 - a) + PEN * a).astype(np.uint8))


@dataclass
class TracedWord:
    text: str
    ink: np.ndarray             # 0..1, H*S rows; as wide as the word's part of the line
    row: int                    # the line it was written in
    setting: int
    surprise: float


def pick_words(sheet: np.ndarray, texts: list[str], inks: list[np.ndarray], reader) -> list[list[TracedWord]]:
    """The best tracing of every word, line by line."""
    where = []
    for r, text in enumerate(texts):
        cuts = word_cuts(sheet[r * ROW:r * ROW + H], text)
        where += [(r, a * S, b * S, w) for a, b, w in zip(cuts, cuts[1:], text.split())]
    crops, labels = [], []
    for r, a, b, w in where:
        for ink in inks:
            c = ink[r * ROW * S:r * ROW * S + H * S, a:b]
            xs = np.flatnonzero((c > .37).any(0))
            crops.append(show(c[:, max(0, xs[0] - 24):xs[-1] + 24] if len(xs) else c))
            labels.append(w)
    seen = np.asarray(reader.surprise(crops, labels)).reshape(-1, len(inks))
    out: list[list[TracedWord]] = [[] for _ in texts]
    for (r, a, b, w), row in zip(where, seen):
        cand = [ink[r * ROW * S:r * ROW * S + H * S, a:b] for ink in inks]
        k = int((row + .015 * np.array([_pieces(c) for c in cand])).argmin())
        out[r].append(TracedWord(w, cand[k], r, k, float(row[k])))
    return out
