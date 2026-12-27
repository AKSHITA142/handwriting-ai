"""A phone photo of handwriting -> its written lines on white paper, without the notebook's ruled lines.

Eruku copies everything it sees, a ruled line too. A blue pen can be told from grey ruling by its colour.
A photo without a clearly blue pen goes on unchanged to the older line cutting (black pen: to be improved).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps

WIDTH = 2300                # every photo is brought to this width; the sizes below fit it


def load(path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _over_paper(a: np.ndarray, size: int) -> np.ndarray:
    """The paper around every pixel."""
    h, w = a.shape
    return cv2.resize(cv2.medianBlur(cv2.resize(a, (w // 4, h // 4)), size), (w, h)).astype(np.float32)


def _tilt(ink: np.ndarray) -> float:
    """Degrees to turn the picture so that the written lines are level."""
    small = cv2.resize(ink.astype(np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape

    def sharp(deg):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)
        return float((np.diff(cv2.warpAffine(small, m, (w, h)).sum(1)) ** 2).sum())

    return max(np.arange(-5, 5.01, .2), key=sharp)


def _dots(soft: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """The dots of i and j that look black, not blue: small, round, as dark as ink, and a stroke of the pen under them."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(((soft < 222) & (pen == 0)).astype(np.uint8), connectivity=8)
    dots = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not (6 <= w <= 26 and 6 <= h <= 26 and max(w, h) <= 1.8 * min(w, h) and area >= .5 * w * h):
            continue
        if soft[y:y + h, x:x + w].min() > 90 or pen[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3].any():
            continue
        dots[i] = pen[y + h + 3:y + h + 60, max(0, x - 12):x + w + 6].any()
    return dots[lab]


def clean_photo(photo: Image.Image) -> tuple[Image.Image, bool]:
    """(photo with only the pen strokes left and level, True), or (the photo itself, False) if the pen is not blue."""
    k = WIDTH / photo.width
    im = cv2.resize(np.array(photo.convert("RGB")), None, fx=k, fy=k,
                    interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    h, w = im.shape[:2]
    diff = np.clip(im[:, :, 2].astype(np.float32) - im[:, :, 0] + 100, 0, 255)
    blue = cv2.GaussianBlur(diff - _over_paper(diff.astype(np.uint8), 101), (0, 0), 1.2)     # bluer than the paper
    grey = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    even = np.clip(grey / np.maximum(_over_paper(grey, 75), 1) * 250, 0, 250)                # shadows removed
    soft = cv2.GaussianBlur(even, (0, 0), .8)
    dark = soft < 190
    if dark.sum() < 500 or (blue[dark] > 15).mean() < .4:        # printed lines are dark too, so not .5
        return photo, False

    seed = min(24.0, .45 * float(np.median(blue[dark])))         # small dots are paler than long strokes
    low = ((soft < 222) & (blue > 7)).astype(np.uint8)
    flat = cv2.morphologyEx((soft < 235).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 70), np.uint8))
    low[(flat > 0) & (blue < 20)] = 0                            # long, flat and hardly blue: ruling
    n, lab = cv2.connectedComponents(low, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[(blue > seed) & (soft < 215)])] = True
    keep[0] = False
    pen = cv2.morphologyEx(keep[lab].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(pen, connectivity=8)
    x, y, cw, ch, area = st.T
    cut_off = (y <= 2) | (y + ch >= h - 2)                       # belongs to a line outside the photo
    letters = ch[1:][area[1:] > 200]
    cut_off |= ch > 6 * (np.median(letters) if len(letters) else h)          # the edge of the page or the table
    solid = (area > .6 * cw * ch) & (cw > 9) & (ch > 40)                     # and pieces of that edge
    cut_off |= solid & ((x < .04 * w) | (x + cw > .96 * w))
    bad = (area < 25) | cut_off | ((cw > 60) & (ch < 12))
    bad[0] = True
    pen = (~bad)[lab].astype(np.uint8)
    pen = cv2.dilate((pen | _dots(soft, pen)).astype(np.uint8), np.ones((3, 3), np.uint8))
    out = np.where(pen > 0, even, 250).astype(np.uint8)
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), _tilt(pen), 1)
    out = cv2.warpAffine(out, turn, (w, h), flags=cv2.INTER_CUBIC, borderValue=250)
    out = cv2.copyMakeBorder(out, 40, 40, 60, 60, cv2.BORDER_CONSTANT, value=250)
    return Image.fromarray(out).convert("RGB"), True


def written_lines(photo: Image.Image) -> tuple[list[Image.Image], bool]:
    """Every written line, top to bottom, and whether the blue-pen cleaning was used."""
    from ml.style.lines import extract_lines
    from ml.style.reference_check import check_reference

    clean, blue = clean_photo(photo)
    return [check_reference(c)[0].convert("RGB") for c in extract_lines(clean, keep_pen_on_ruling=True, keep_words=blue)], blue
