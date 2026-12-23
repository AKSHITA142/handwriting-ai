"""Local test of the ballpoint pipeline (ml/handwriting/ballpoint.py, tools/ballpoint.py): no GPU, no network.

    .venv/bin/python tools/test_ballpoint.py
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ml.handwriting import ballpoint as bp  # noqa: E402
from ml.handwriting.lines import stack, text_lines  # noqa: E402
from tools.ballpoint import finish  # noqa: E402
from tools.test_pipeline import FAILED, TEXT, check, drawn  # noqa: E402


def refused(name, f, *a):
    try:
        f(*a)
        check(name, False)
    except ValueError:
        check(name, True)


def dots(word) -> int:
    """Separate pieces of ink at the right end of a word, small and low."""
    n, _, st, _ = cv2.connectedComponentsWithStats((word.strip < 170).astype(np.uint8))
    return sum(max(st[c, 2], st[c, 3]) < 40 and st[c, 0] > word.strip.shape[1] - 60 for c in range(1, n))


def main():
    paras = text_lines(TEXT)
    texts = [t for p in paras for t in p]
    images = [drawn(t).convert("L") for t in texts]
    pages, rows, blue = bp.make_pages(images, paras)
    check("the page says the whole text", " ".join(rows).split() == TEXT.split())
    check("empty line between the paragraphs", rows.count("") == 1)
    a = np.array(pages[0].convert("RGB")).astype(int)
    check("the writing has the chosen ink", (abs(a - np.array(bp.INK)).max(2) <= 6).sum() > 3000)
    # apart from the ink the page is the one the tracing pipeline would lay out
    from ml.handwriting import page
    words = [[w for t in p for w in bp._words(bp.blue_sheet([drawn(t).convert("L")]), drawn(t).convert("L"), t)] for p in paras]
    mine, theirs = bp.flow_pages(words), page.flow_pages(words)
    dark = [np.array(p[0][0].convert("RGB"))[:, :, 0] < 120 for p in (mine, theirs)]
    check("same layout as page.py", mine[1] == theirs[1] and (dark[0] != dark[1]).mean() < .002, str((dark[0] != dark[1]).mean()))

    sheet = Image.open(io.BytesIO(stack(images)))
    check("blue sheet is as big as eruku.png", blue.shape[:2] == (sheet.height, sheet.width))
    back = bp.split_sheet(sheet, len(texts))
    check("eruku.png gives the same blue writing", np.array_equal(bp.with_page_ink(bp.blue_sheet(bp.thinner(back))), blue))
    dark = bp.blue_sheet(bp.thinner(images))
    check("the lighter ink changes no stroke", np.array_equal(dark[:, :, 0] < 250, blue[:, :, 0] < 251.5)
          or ((dark[:, :, 0] < 200) & (blue[:, :, 0] > 230)).sum() == 0 == ((dark[:, :, 0] == 255) & (blue[:, :, 0] < 255)).sum())
    refused("eruku.png of another text is refused", bp.split_sheet, sheet, len(texts) + 1)
    refused("an empty picture is refused", bp.make_pages, [Image.new("L", (300, 64), 255) for _ in texts], paras)
    refused("a missing picture is refused", bp.make_pages, images[:-1], paras)

    # Eruku often writes the full stop twice, very close together: exactly one must stay
    im = Image.new("L", (300, 64), 255)
    d = ImageDraw.Draw(im)
    d.line([(20, 45), (30, 20), (40, 45), (60, 20), (80, 45)], fill=90, width=2)
    d.rectangle([92, 43, 94, 45], fill=90)
    one = bp._words(bp.blue_sheet([im]), im, "word.")[-1]
    d.rectangle([97, 43, 99, 45], fill=90)
    two = bp._words(bp.blue_sheet([im]), im, "word.")[-1]
    check("one full stop stays", dots(one) == dots(two) == 1, f"{dots(one)} {dots(two)}")
    check("and it stays whole", -4 <= two.strip.shape[1] - one.strip.shape[1] <= 8 and two.strip[:, -14:].min() < 110,
          f"{one.strip.shape[1]} {two.strip.shape[1]} {two.strip[:, -14:].min()}")

    d.rectangle([92, 43, 95, 46], fill=255)
    d.point([(92, 44), (92, 45)], fill=130)                      # the first one tiny, the second one good
    faint = bp._words(bp.blue_sheet([im]), im, "word.")[-1]
    check("the darker of two full stops stays", dots(faint) == 1 and faint.strip[:, -14:].min() < 110)

    # a thick pen becomes a ballpoint; nothing falls apart, the stop stays, thin writing is not touched
    def strokes(width):
        im = Image.new("L", (420, 64), 255)
        d = ImageDraw.Draw(im)
        for x in range(20, 360, 60):
            d.line([(x, 45), (x + 10, 18), (x + 20, 45), (x + 40, 45)], fill=40, width=width)
        d.ellipse([385, 41, 390, 46], fill=40)
        return im

    def size(im):
        _, m, d = bp._middle(np.array(im))
        return 2 * d[m].mean() / 4, cv2.connectedComponents((np.array(im) < 150).astype(np.uint8))[0]

    thick, slim = strokes(6), strokes(2)
    done = bp.thinner([thick])[0]
    check("thick strokes become thin", size(thick)[0] > 4.5 and size(done)[0] < 3.2, f"{size(thick)[0]} {size(done)[0]}")
    check("thinner strokes stay whole, the stop too", size(done)[1] == size(thick)[1], f"{size(done)[1]} {size(thick)[1]}")
    check("thin writing is not touched", bp.thinner([slim])[0] is slim)
    check("empty pictures are left alone", len(bp.thinner([Image.new("L", (99, 64), 255)])) == 1)

    with tempfile.TemporaryDirectory() as tmp:
        finish(images, paras, Path(tmp))
        check("all files are written", {f.name for f in Path(tmp).iterdir()} ==
              {"eruku.png", "ballpoint.png", "page_1.png", "pages.pdf"})


if __name__ == "__main__":
    main()
    print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
    sys.exit(bool(FAILED))
