"""Test ml/own_page without a GPU: drawn notebook pages, photographed carelessly.

    .venv/bin/python tools/test_own_page.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ml.handwriting.document import eruku_lines, parts_of  # noqa: E402
from ml.own_page.place import RIGHT, write_on  # noqa: E402
from ml.own_page.scan import H, LEFT_SPACE, W, PageProblem, scan  # noqa: E402
from tools.test_pipeline import FAILED, check, drawn  # noqa: E402

PW, PH = 1000, 1400
LINES = list(range(210, 1340, 40))              # 29 lines, a red header line above them, a margin line at 140


def sheet(rule=(120, 125, 150), margin=True, paper=(244, 240, 246)) -> np.ndarray:
    a = np.full((PH, PW, 3), paper, np.uint8)
    if rule:
        for y in LINES:
            cv2.line(a, (0, y), (PW, y), rule, 2)
    if margin:
        cv2.line(a, (0, 165), (PW, 165), (225, 130, 160), 3)
        cv2.line(a, (140, 0), (140, PH), (225, 130, 160), 3)
    return a


def shot(a: np.ndarray, corners, size=(1300, 1700), shade=(1., .6)) -> Image.Image:
    """The sheet on a dark table, its corners there in the photo, darker to one side."""
    rng = np.random.default_rng(0)
    h, w = a.shape[:2]
    P = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(corners))
    on = cv2.warpPerspective(a, P, size, flags=cv2.INTER_AREA).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((h, w), np.uint8), P, size)
    table = np.float32([80, 60, 45]) + cv2.resize(rng.normal(0, 10, (400, 10)).astype(np.float32), size)[..., None]
    out = np.where(mask[..., None] > 0, on, table) * np.linspace(*shade, size[0])[None, :, None]
    return Image.fromarray(np.clip(out + rng.normal(0, 2, out.shape), 0, 255).astype(np.uint8))


def with_next_page(a: np.ndarray) -> np.ndarray:
    """An open notebook: the lines dip into the fold and climb out of it on the next page."""
    both = np.concatenate([a, sheet(margin=False)[:, :160]], 1)
    x = np.arange(both.shape[1], dtype=np.float32)
    dip = 16 * np.exp(-np.abs(x - PW) / 45)
    my, mx = np.mgrid[0:PH, 0:both.shape[1]].astype(np.float32)
    out = cv2.remap(both, mx, my - dip[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[:, PW - 2:PW + 3] = out[:, PW - 2:PW + 3] // 2
    return out


def straight(page, name: str) -> None:
    """Every line to write on is a printed line, on the left as well as on the right."""
    g = np.array(page.image.convert("L")).astype(int)
    worst = 0
    for y in page.rows:
        for x in np.linspace(.06 * W, .94 * W, 9).astype(int):
            band = g[int(y) - 30:int(y) + 31, x - 12:x + 13].mean(1)
            worst = max(worst, abs(int(band.argmin()) - 30))
    check(f"{name}: lines are straight and known", worst <= 9, f"{worst} px")


def refused(photo) -> bool:
    try:
        scan(photo)
    except PageProblem:
        return True
    return False


def test_scan():
    level = [[150, 150], [1150, 150], [1150, 1550], [150, 1550]]
    tilted = [[330, 110], [1200, 260], [980, 1600], [80, 1430]]
    below = [[300, 250], [1000, 270], [1230, 1600], [60, 1560]]
    for name, corners in (("level", level), ("tilted", tilted), ("from below", below)):
        photo = shot(sheet(), corners)
        p = scan(photo)
        check(f"{name}: all lines, not the red ones", p.lines == len(LINES), str(p.lines))
        check(f"{name}: margin line", p.margin and abs(p.left / W - .14) < .012, f"{p.left / W:.3f}")
        off = max(np.hypot(a - c, b - d) for (a, b), (c, d) in zip(p.corners, corners)) if name == "level" else 0
        check(f"{name}: only the page", off < 25 and np.array(p.image.convert("L"))[::40, ::40].min() > 90, f"{off:.0f}")
        straight(p, name)
    for name, turn in (("turned left", 1), ("turned right", 3)):
        p = scan(Image.fromarray(np.rot90(np.array(shot(sheet(), level)), turn)))
        check(f"{name}: upright again", p.margin and abs(p.left / W - .14) < .012 and p.lines == len(LINES))
    g = np.array(scan(shot(sheet(), level, shade=(1.05, .35))).image.convert("L")).astype(int)
    check("shadow is gone", abs(np.median(g[:, 500:700]) - np.median(g[:, -300:-100])) < 6)

    a = with_next_page(sheet())
    p = scan(shot(a, [[90, 150], [1210, 150], [1210, 1500], [90, 1500]]))
    check("open notebook: the next page is cut off", p.lines == len(LINES) and abs(p.left / W - .14) < .012, f"{p.left / W:.3f}")
    straight(p, "open notebook")

    p = scan(shot(sheet(margin=False), tilted))
    check("no margin line: a left space of our own", not p.margin and p.left == LEFT_SPACE * W and p.lines == len(LINES), str(p.lines))
    p = scan(shot(sheet(rule=None, margin=False), tilted))
    check("a page without lines", p.lines == 0 and len(p.rows) > 20 and np.array(p.image.convert("L"))[60:-60, 60:-60].min() > 180)
    check("half a page is refused", refused(shot(sheet(), level).crop((100, 100, 620, 1000))))
    check("a wide strip of a page is refused", refused(shot(sheet(), [[100, 100], [1400, 100], [1400, 700], [100, 700]], (1500, 800))))
    check("a tiny photo is refused", refused(Image.new("RGB", (300, 400), "white")))


TEXT = """My holidays

We went to the sea and stayed there for two weeks because the weather was good all the time.

1. We played in the sand and we built a very big castle with four towers and a long wall around it.
2. We swam every day before breakfast.
- We ate fish in the evening.

What I liked best

The long evenings at the beach were the best part of our holidays this year."""


def test_place():
    p = scan(shot(sheet(), [[150, 150], [1150, 150], [1150, 1550], [150, 1550]]))
    parts = parts_of(TEXT)
    images = lambda q: [drawn(t).convert("L") for t in eruku_lines(q)]
    pages, rows = write_on(p, images(parts), parts)
    check("every word is there", " ".join(" ".join(rows).split()) == " ".join(TEXT.split()), str(rows)[:200])
    check("heading first, then an empty line", rows[0] == "My holidays" and rows[1] == "")
    i = next(k for k, r in enumerate(rows) if r.startswith("1."))
    j = next(k for k, r in enumerate(rows) if r.startswith("2."))
    check("an empty line between points while there is room", rows[i - 1] == "" and rows[j - 1] == "" and j > i + 2)

    ink = np.array(p.image).astype(int).sum(2) - np.array(pages[0]).astype(int).sum(2) > 150
    at = lambda n: np.flatnonzero(ink[int(p.rows[n]) - 45:int(p.rows[n]) - 4].any(0))
    first = at(0)
    check("heading in the middle", abs((first[0] + first[-1]) / 2 - (p.left + W * RIGHT) / 2) < 40)
    check("heading underlined", ink[int(p.rows[0]) + 4:int(p.rows[0]) + 45, first[0]:first[-1]].any(0).mean() > .95)
    check("text right of the margin line", all(at(n)[0] > p.left + 8 for n, r in enumerate(rows) if r and r[:2] not in ("1.", "2.", "- ") and r != "-"))
    check("numbers left of it", 0 < at(i)[0] < p.left - 20 and not ink[:, int(p.left) - 8:int(p.left) + 12].any())
    check("the next line of a point starts under its text", at(i + 1)[0] > p.left + 8)
    check("nothing over the right edge or in the space on top", not ink[:, int(W * .97):].any() and not ink[:int(p.rows[0]) - 110].any())

    many = parts_of("Rules\n\n" + "\n".join(f"{n}. We always come to school on time." for n in range(1, 41)))
    pages, rows = write_on(p, images(many), many)
    check("a long list: no empty lines, more pages", rows[2:].count("") == 0 and len(pages) == 2, f"{len(pages)} {rows[2:].count('')}")
    check("every page is A4", all(x.size == (W, H) for x in pages))


if __name__ == "__main__":
    test_scan()
    test_place()
    print("\n" + (f"{len(FAILED)} FAILED: {FAILED}" if FAILED else "all passed"))
    sys.exit(bool(FAILED))
