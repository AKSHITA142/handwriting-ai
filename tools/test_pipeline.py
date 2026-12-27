"""Local test of the main pipeline (ml/handwriting, tools/my_handwriting.py) with drawn lines and a fake reading model: no GPU, no network, nothing kept.

    .venv/bin/python tools/test_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ml.handwriting import choose, soft_pen  # noqa: E402
from ml.handwriting.lines import SAMPLE_TEXT, WIDTH, drop_specks, pairs_to_try, sample_sheet, text_lines  # noqa: E402
from ml.handwriting.page import FAR, Placed, baseline, fill_rows, flow_pages, make_pages  # noqa: E402
from ml.handwriting.read_page import match  # noqa: E402
from ml.handwriting.photo import clean_photo, written_lines  # noqa: E402
from ml.handwriting.writer import failed, halves, side_by_side  # noqa: E402
from tools.my_handwriting import parse_pairs  # noqa: E402

TEXT = ("The quick brown fox jumps over the lazy dog today. Pack my box with 5 dozen liquor jugs, before!\n\n"
        "My exam is on 12/03/2026 at 4:58 PM. In room 79, writing every letter clearly matters a lot.")
FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


class FakeReader:
    """Thinks a word is worse the fewer dark pixels it has."""

    def surprise(self, images, texts, batch=24):
        return np.array([5.0 / (1 + (np.array(im.convert("L")) < 128).sum() / 50) for im in images])


def drawn(text: str, ink: int = 40, faint: int = -1, dy: int = 0) -> Image.Image:
    """One 64-px line; word number `faint` is written thinly and pale."""
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default(34)
    im = Image.new("L", (64 + 26 * len(text), 64), 255)
    d, x = ImageDraw.Draw(im), 12
    for i, w in enumerate(text.split()):
        d.text((x, 10 + dy), w, fill=150 if i == faint else ink, font=font)
        x += int(d.textlength(w, font=font)) + 26
    return im.crop((0, 0, x, 64)).convert("RGB")


def test_match():
    page = ["The quick brown fox jumps over the", "lazy dog today. Pack my box with", "5 dozen liquor jugs, before! sphinx of"]
    read = ["The quick brown fox jumps over the", "lazy dog today pack my box with", "5 dozen liquor jugs, before 1 sphimx of"]
    check("every line picture gets the words of its own line", match(read, page) == page)
    check("a stain between the lines gets none", match([read[0], "0 0", *read[1:]], page) == [page[0], None, *page[1:]])
    check("a line the page reader left out", match(read, [page[0], page[2]]) == [page[0], None, page[2]])
    check("a line the cutting left out", match([read[0], read[2]], page) == [page[0], page[2]])
    check("two lines read as one are not used", match(read, [page[0] + " " + page[1], page[2]]) == [None, None, page[2]])
    check("nothing read: nothing changes", match(read, []) == [None] * 3 and match([], page) == [])
    twice = ["Practice makes a man perfect.", "Practice makes a man perfect."]
    check("the same line written twice", match(twice, twice) == twice)


def test_lines():
    paras = text_lines(TEXT)
    check("eruku lines keep every word in order", " ".join(t for p in paras for t in p).split() == TEXT.split())
    check("eruku lines are short enough", all(len(t) <= WIDTH for p in paras for t in p))
    check("no very short last line", all(len(p[-1]) >= 15 for p in paras), str(paras))
    check("a very long word stays whole", text_lines("a " + "x" * 60) == [["a", "x" * 60]])
    check("an empty text gives no lines", text_lines(" \n\n") == [])


def test_photo():
    says = ["My mother is the best person I know.", "She is always there for me, no matter",
            "what. When I am sad, she makes me"]
    page = Image.new("RGB", (1200, 420), (214, 212, 226))
    d = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf", 52)
    except OSError:
        font = ImageFont.load_default(52)
    for y in range(20, 420, 100):
        d.line([(0, y + 68), (1200, y + 68)], fill=(150, 148, 158), width=2)
    for k, t in enumerate(says):
        d.text((60, 25 + 100 * k), t, fill=(50, 60, 165), font=font)
    d.text((600, 385), "cut off", fill=(50, 60, 165), font=font)           # belongs to the next line
    for turn in (0, 2):
        photo = page.rotate(turn, fillcolor=(214, 212, 226), resample=Image.Resampling.BICUBIC)
        lines, blue = written_lines(photo)
        check(f"blue pen photo, turned {turn} degrees: 3 lines", blue and len(lines) == 3, f"{blue} {len(lines)}")
    g = np.array(clean_photo(page)[0].convert("L"))
    check("the ruled lines are gone", ((g < 225).sum(1) > .5 * g.shape[1]).sum() == 0)
    check("the ink is still there", (g < 180).sum() > 10000, str((g < 180).sum()))
    dark = page.copy()
    d = ImageDraw.Draw(dark)
    for y in range(20, 420, 100):
        d.line([(0, y + 68), (1200, y + 68)], fill=(95, 90, 95), width=5)
    for x in (20, 30):
        d.line([(x, 0), (x, 420)], fill=(110, 70, 90), width=4)
    lines, blue = written_lines(dark)
    check("blue pen on dark printed lines: cleaned too, no margin line in it", blue and len(lines) == 3
          and all(np.array(im.convert("L"))[:, :6].min(1).mean() > 150 for im in lines), f"{blue} {len(lines)}")
    grey = page.convert("L").convert("RGB")
    check("a pen that is not blue: the photo goes on unchanged", clean_photo(grey) == (grey, False))

    # a short word far from the next one is no dirt, and a black dot over a blue stroke belongs to it
    page = Image.new("RGB", (1200, 420), (214, 212, 226))
    d = ImageDraw.Draw(page)
    for k, t in enumerate(says):
        d.text((200, 25 + 100 * k), t, fill=(50, 60, 165), font=font)
    without = written_lines(page)[0][1].width
    d.text((70, 125), "in", fill=(50, 60, 165), font=font)
    d.ellipse((900, 300, 905, 305), fill=(20, 20, 20))                     # a black speck with nothing under it
    lines, _ = written_lines(page)
    check("a short word at the start of a line stays", len(lines) == 3 and lines[1].width > without + 40, f"{without} {[x.width for x in lines]}")
    before = np.array(clean_photo(page)[0].convert("L"))
    d.line([(1000, 340), (1000, 365)], fill=(50, 60, 165), width=4)
    d.ellipse((997, 322, 1003, 328), fill=(20, 20, 20))
    after = np.array(clean_photo(page)[0].convert("L"))
    k = 2300 / 1200
    spot = lambda g, x, y: g[int(40 + y * k) - 8:int(40 + y * k) + 9, int(60 + x * k) - 8:int(60 + x * k) + 9].min()
    check("the black dot of an i stays", spot(after, 1000, 325) < 120, str(spot(after, 1000, 325)))
    check("a black speck does not", spot(before, 902, 302) > 200, str(spot(before, 902, 302)))


def test_samples():
    lines = [Image.new("RGB", (w, 100)) for w in (1500, 1450, 1500, 1400, 1450, 1500, 1480, 300)]
    pairs = pairs_to_try(lines)
    check("four different pairs of long lines", len(set(pairs)) == 4 and all(7 not in p for p in pairs), str(pairs))
    check("every long line is tried", {i for p in pairs for i in p} >= {1, 2, 3, 4, 5, 6}, str(pairs))
    check("a photo with one line works", pairs_to_try(lines[:1]) == [(0,)])
    check("a photo with two lines works", pairs_to_try(lines[:2]) == [(0, 1)])
    s = sample_sheet([[drawn("one two"), drawn("three")], [drawn("four")]], ["A", "B"])
    check("sample sheet", s.height > 200)
    im = drawn("one two").convert("L")
    dirty = im.copy()
    dirty.paste(90, (1, 30, 3, 32))
    check("a speck left of the line is removed", (np.array(drop_specks(dirty, "one two"))[:, :6] == 255).all())
    check("the writing itself stays", (np.array(drop_specks(im, "one two")) == np.array(im)).all())
    for name, img, stopped, want in (("a good line", drawn("one two three"), True, False),
                                     ("a line that ran away", drawn("one two three"), False, True),
                                     ("a line with missing words", drawn("one"), True, True)):
        check(f"{name}: written again = {want}", failed(SimpleNamespace(image=img, stopped=stopped), "one two three") == want)
    two = side_by_side([SimpleNamespace(image=drawn(t), stopped=True) for t in halves("one two three four")])
    check("a line written in two halves is one good line", halves("one two three four") == ["one two", "three four"]
          and not failed(two, "one two three four"))
    for use, ok in (("4+5,6+7", True), ("9+1", False), ("a", False)):
        try:
            good = parse_pairs(use, 8) == [(3, 4), (5, 6)]
        except SystemExit:
            good = False
        check(f"--use {use}", good == ok)


def test_baseline():
    def line(bars):
        g = np.full((256, 2000), 255, np.uint8)
        for x in range(0, 1200, 30):                                       # small letters from row 140 to 190
            g[140:190, x:x + 6] = 0
        g[95:102, :bars] = 0                                               # the long bars of t
        return g

    check("the bottom of the small letters is found", abs(baseline(line(0)) - 190) < 8, str(baseline(line(0))))
    check("bars of t alone mislead it", abs(baseline(line(1900)) - 190) > FAR, str(baseline(line(1900))))
    check("the height of the other lines puts it right", abs(baseline(line(1900), 188) - 190) < 8, str(baseline(line(1900), 188)))
    check("a line close to the others keeps its own height", baseline(line(0), 175) == baseline(line(0)))


def test_flow():
    rng = np.random.default_rng(1)
    words = []
    for i in range(500):
        s = np.full((330, int(rng.integers(60, 900))), 255, np.uint8)
        s[150:190, 4:-4] = 0
        words.append(Placed(f"w{i}", s, 160))
    rows = fill_rows(words, 4000)
    wide = [sum(w.strip.shape[1] for w in r) + sum(w.gap for w in r[:-1]) for r in rows]
    check("no row is too wide", max(wide) <= 4000)
    check("a word moves down only when it does not fit",
          all(wide[i] + rows[i][-1].gap + rows[i + 1][0].strip.shape[1] > 4000 for i in range(len(rows) - 1)))
    pages, written = flow_pages([words[:250], words[250:]])
    check("long text goes on to more pages", len(pages) > 1, str(len(pages)))
    check("no word lost or out of order", " ".join(written).split() == [w.text for w in words])
    check("every page has writing", all((np.array(p)[:, :, 0] < 60).sum() > 1000 for p in pages))
    wide_word = [Placed("long", np.zeros((330, 9000), np.uint8), 160)]
    page = np.array(flow_pages([wide_word])[0][0])
    check("a word wider than the page is shrunk, not cut", (page[:, -20:, 0] > 100).all())


def stuck(line, setting):
    import time
    time.sleep(60)


def test_soft_pen():
    import time
    im = Image.new("L", (200, 64), 255)
    d = ImageDraw.Draw(im)
    d.line([(20, 40), (60, 40)], fill=90, width=3)
    d.line([(63, 40), (100, 40)], fill=90, width=3)                        # a stroke broken for 2 px
    d.arc([(120, 25), (145, 45)], 50, 310, fill=90, width=3)               # an open "c"
    out = soft_pen.trace_line(np.array(im), soft_pen.SETTINGS[-1])
    check("a small break is joined", (out[150:170, 25 * 4:95 * 4].max(0) > .5).all())
    check("an open letter stays open", out[30 * 4:40 * 4, 142 * 4:150 * 4].max() < .4)
    blank = soft_pen.trace_line(np.full((64, 200), 255, np.uint8), soft_pen.SETTINGS[0])
    check("an empty line gives no ink and no error", not blank.any())
    w = Image.new("L", (120, 64), 255)
    d = ImageDraw.Draw(w)
    d.line([(20, 25), (20, 45)], fill=90, width=3)
    d.rectangle([19, 14, 21, 16], fill=90)
    d.line([(30, 25), (30, 45)], fill=90, width=3)
    d.rectangle([36, 43, 38, 45], fill=90)
    d.rectangle([42, 43, 44, 45], fill=90)                                 # Eruku often writes the stop twice
    stop, dots = soft_pen.full_stop(np.array(w)), soft_pen.i_dots(np.array(w), "il.")
    check("the full stop is found once, at the first mark", stop and 35 <= stop[0] <= 39, str(stop))
    check("the i-dot is found", len(dots) == 1 and dots[0][1] == 14, str(dots))
    check("a word without i gets no i-dot", soft_pen.i_dots(np.array(w), "ll.") == [])
    check("the pen on the ink is better than a pen beside it",
          soft_pen.unlike(out, soft_pen._ink(np.array(im))) < soft_pen.unlike(np.roll(out, 60, 0), soft_pen._ink(np.array(im))))
    pen = np.zeros((256, 400), np.float32)
    pen[100:160, 40:47] = pen[100:107, 40:80] = pen[153:160, 80:87] = 1    # an "n" of which only the foot is left
    check("a loose bit the word cannot have is found", len(soft_pen.loose_bits(pen, "n")[1]) == 1)
    check("a full stop is not a loose bit", soft_pen.loose_bits(pen, "r.")[1] == [])
    tied = soft_pen.tie(pen, "n")
    check("the loose bit is tied to its letter", soft_pen._pieces(tied) == 1 and soft_pen._pieces(pen) == 2)
    check("a real full stop is not tied", (soft_pen.tie(pen, "r.") == pen).all())
    two = np.zeros((256, 200), bool)
    two[60:180, 50] = two[60:180, 80] = two[100, 50:81] = True             # two letters and a link between them
    ink = cv2.dilate(two.astype(np.float32), np.ones((9, 9)))
    ink[:, 58:73] = 0
    check("a link over empty paper is removed", not soft_pen._cut_bridges(two, ink)[100, 65])
    ink[96:105, 58:73] = .5
    check("a stroke with ink under it stays", soft_pen._cut_bridges(two, ink)[100, 65])
    t0 = time.monotonic()
    try:
        soft_pen.trace_all(np.full((78, 200), 255, np.uint8), limit=2, work=stuck)
        check("stuck tracing is stopped", False)
    except ValueError:
        check("stuck tracing is stopped", time.monotonic() - t0 < 10)


def test_choose():
    class Reader:
        """Reads everything right, except in pale pictures, and is less sure of pale words."""

        def read(self, im):
            g = np.array(im.convert("L"))
            return "The quick for" if g.min() > 100 else " ".join(SAMPLE_TEXT)

        def surprise(self, images, texts):
            return np.array([np.array(im.convert("L")).min() / 50 for im in images])

    def torn(im):
        g = np.array(im.convert("L"))
        g[::5] = 255
        return Image.fromarray(g)

    clean, pale = [drawn(t) for t in SAMPLE_TEXT], [drawn(t, ink=150) for t in SAMPLE_TEXT]
    white = [Image.new("RGB", (400, 64), "white")] * 2
    broken = [torn(im) for im in clean]
    top, scores = choose.best([white, pale, broken, clean], Reader())
    check("the clean sample is recommended", top == 3, str([s.total for s in scores]))
    check("an empty sample is the worst", max(range(4), key=lambda i: scores[i].total) == 0)
    check("broken letters count", scores[2].broken > scores[3].broken)
    line, stain = Image.new("L", (1500, 110), 255), Image.new("L", (1100, 200), 255)
    says = ["may the saddest day of your future be no", "worse than the happiest day of your past."]
    check("a stain in the photo is not a line", choose.written([stain, line, line], ["1907", *says]) == [1, 2])
    check("real lines are all used", choose.written([line, line], says) == [0, 1])


def test_whole():
    paras = text_lines(TEXT)
    pages, rows = make_pages([drawn(t) for p in paras for t in p], paras, FakeReader())
    check("the page says the whole text", " ".join(rows).split() == TEXT.split())
    check("empty line between the paragraphs", rows.count("") == 1)
    a = np.array(pages[0].convert("RGB")).astype(int)
    blue = (a[:, :, 2] - a[:, :, 0] > 70) & (a[:, :, 0] < 90)
    check("the writing is in blue pen", blue.sum() > 5000, str(blue.sum()))
    pages, rows = make_pages([drawn(t) for p in paras for t in p], paras, FakeReader(), pen="new")
    check("new pen: the page says the whole text", " ".join(rows).split() == TEXT.split())
    try:
        make_pages([Image.new("RGB", (300, 64), "white") for p in paras for _ in p], paras, FakeReader())
        check("an empty picture from Eruku is refused", False)
    except ValueError:
        check("an empty picture from Eruku is refused", True)


if __name__ == "__main__":
    test_match()
    test_lines()
    test_photo()
    test_samples()
    test_baseline()
    test_flow()
    test_soft_pen()
    test_choose()
    test_whole()
    print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
    sys.exit(bool(FAILED))
