"""Cut a notebook page photo into clean handwritten lines (deskew, ruling removal, line split)."""
import numpy as np
import cv2
from PIL import Image, ImageOps


def _rect(w, h):
    return cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, int(w)), max(1, int(h))))


def _ruling_angle(binv: np.ndarray) -> float:
    """Median angle (degrees) of long near-horizontal lines; 0 if none found."""
    h, w = binv.shape
    segs = cv2.HoughLinesP(binv, 1, np.pi / 720, threshold=int(w * 0.15),
                           minLineLength=int(w * 0.25), maxLineGap=int(w * 0.02))
    if segs is None:
        return 0.0
    angles, weights = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 10:
            angles.append(a); weights.append(np.hypot(x2 - x1, y2 - y1))
    if not angles:
        return 0.0
    order = np.argsort(angles)
    cum = np.cumsum(np.array(weights)[order])
    return float(np.array(angles)[order][np.searchsorted(cum, cum[-1] / 2)])   # weighted median


def _split_at_valleys(band, proj, min_gap):
    """Split a band holding several closely spaced text lines at deep valleys of the projection."""
    a, b = band
    seg = proj[a:b]
    if len(seg) < 2 * min_gap:
        return [band]
    # peaks: maxima within a +-min_gap window that are reasonably strong
    peaks = [i for i in range(len(seg))
             if seg[i] == seg[max(0, i - min_gap):i + min_gap + 1].max() and seg[i] > 0.2 * seg.max()]
    dedup = []
    for p in peaks:
        if not dedup or p - dedup[-1] > min_gap:
            dedup.append(p)
    cuts = []
    for p1, p2 in zip(dedup, dedup[1:]):
        v = p1 + int(np.argmin(seg[p1:p2]))
        if seg[v] < 0.4 * min(seg[p1], seg[p2]):
            cuts.append(a + v)
    edges = [a] + cuts + [b]
    return [[edges[i], edges[i + 1]] for i in range(len(edges) - 1)]


def _hough_ruling(binv: np.ndarray) -> np.ndarray:
    """Mask of long, nearly straight, nearly horizontal segments (ruled lines that are
    curved or tilted differently from the page, which a horizontal kernel misses)."""
    h, w = binv.shape
    mask = np.zeros_like(binv)
    segs = cv2.HoughLinesP(binv, 1, np.pi / 720, threshold=int(w * 0.12),
                           minLineLength=int(w * 0.15), maxLineGap=int(w * 0.006))
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) < 8:
                cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
    return mask


def _trim_isolated_ends(ids, stats, w, gap_frac=0.04, area_frac=0.06, core_h=None, keep_words=False):
    """Drop marks at the left/right ends of a line that are not text:
    - thin vertical ticks (margin-line dashes) standing apart from the first/last word,
    - groups of marks far from the text that are small or flat (page curl, ruling pieces).

    Components are grouped into horizontal clusters (x-ranges closer than gap_frac*w
    join the same cluster).
    keep_words: a small group with a mark as tall and wide as a letter is a short word ("in"), not dirt.
    """
    ids = sorted(ids, key=lambda i: stats[i][0])
    if len(ids) < 3:
        return ids

    if core_h:
        # text extent = marks at least half a letter tall that are not thin vertical ticks
        def thin(i):
            return stats[i][2] <= 0.15 * stats[i][3]
        def flat_shape(i):
            return stats[i][3] < 0.8 * core_h and stats[i][2] > 4 * stats[i][3]
        text = [i for i in ids if stats[i][3] >= 0.5 * core_h and not thin(i) and not flat_shape(i)]
        if text:
            tl = min(stats[i][0] for i in text)
            tr = max(stats[i][0] + stats[i][2] for i in text)
            kept = []
            for i in ids:
                x, y, bw, bh, _ = stats[i]
                gap = max(x - tr, tl - (x + bw))                        # >0 means outside the text
                tick = thin(i) and gap > 0.02 * w                       # margin-line dash
                flat = flat_shape(i) and gap > 0.01 * w                 # ruling / curl sliver
                left_side = x + bw <= tl
                dot = max(bw, bh) < 0.35 * core_h and gap > (0.012 if left_side else 0.04) * w  # speck
                if not (tick or flat or dot):
                    kept.append(i)
            ids = kept
            if len(ids) < 3:
                return ids

    clusters = []                                   # [x_left, x_right, [ids], area, y_top, y_bot]
    for i in ids:
        x, y, bw, bh, a = stats[i]
        if clusters and x <= clusters[-1][1] + gap_frac * w:
            c = clusters[-1]
            c[1] = max(c[1], x + bw); c[2].append(i); c[3] += a
            c[4] = min(c[4], y); c[5] = max(c[5], y + bh)
        else:
            clusters.append([x, x + bw, [i], a, y, y + bh])
    total = sum(c[3] for c in clusters) or 1

    def junk(c):
        small = c[3] < area_frac * total and not (keep_words and core_h and any(
            stats[i][3] >= 0.6 * core_h and stats[i][2] >= 0.5 * stats[i][3] for i in c[2]))
        height, width = c[5] - c[4], c[1] - c[0]
        flat = core_h is not None and height < 0.6 * core_h and width > 2.5 * height
        return small or flat

    while len(clusters) > 1 and junk(clusters[0]):
        clusters.pop(0)
    while len(clusters) > 1 and junk(clusters[-1]):
        clusters.pop()
    return [i for c in clusters for i in c[2]]


def _pen_on_ruling(rgb: np.ndarray, binv: np.ndarray, ink: np.ndarray, ruling: np.ndarray):
    """Pen strokes that were erased together with the ruled line they sit on.

    Learns from this photo what the pen looks like (middle of the strokes kept so far) and what the
    bare ruled line looks like (ruling far from any stroke), in colour, and gives back the erased
    pixels that look like pen and touch a stroke. Returns (mask, separation); an empty mask when
    pen and line look too alike to tell apart (e.g. a black pen on dark grey lines).
    """
    empty = np.zeros_like(ink)
    chans = []
    for c in range(3):                                      # each colour relative to the paper around it
        ch = rgb[..., c]
        bg = cv2.medianBlur(cv2.dilate(ch, np.ones((7, 7), np.uint8)), 31)
        chans.append(cv2.divide(ch, bg, scale=255))
    x = np.dstack(chans).astype(np.float32)
    pen = (cv2.erode(ink, _rect(3, 3)) > 0)
    near_ink = cv2.dilate(ink, _rect(25, 25)) > 0
    line = (cv2.bitwise_and(binv, ruling) > 0) & ~near_ink
    if pen.sum() < 500 or line.sum() < 500:
        return empty, 0.0
    a, b = x[pen], x[line]
    ma, mb = a.mean(0), b.mean(0)
    cov = np.cov(a.T) + np.cov(b.T) + np.eye(3)
    axis = np.linalg.solve(cov, ma - mb)                    # Fisher: the colour direction that separates best
    pa, pb = a @ axis, b @ axis
    sep = float((pa.mean() - pb.mean()) / (pa.std() + pb.std() + 1e-6))
    if sep < 1.0:
        return empty, sep
    cut = (pa.mean() * pb.std() + pb.mean() * pa.std()) / (pa.std() + pb.std())
    cand = ((x @ axis > cut) & (binv > 0) & (ruling > 0) & (ink == 0)).astype(np.uint8) * 255
    # the line's own edge can look pen-coloured, but only as a sliver: a real stroke is about as
    # thick as the pen, so drop what is much thinner than that
    core = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = core[(core > 1) & (core >= cv2.dilate(core, _rect(3, 3)))]
    pen_w = 2 * float(np.median(ridge)) if ridge.size else 4.0
    thick = cv2.morphologyEx(cv2.bitwise_or(ink, cand), cv2.MORPH_OPEN, _rect(1, max(2, round(0.7 * pen_w))))
    cand = cv2.bitwise_and(cand, thick)
    # keep only pieces that join a stroke; lone pen-coloured dots on the line are noise
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    touch = np.unique(lab[(cv2.dilate(ink, _rect(3, 3)) > 0) & (cand > 0)])
    good = np.zeros(n, bool)
    good[touch] = True
    good[0] = False
    good &= st[:, 4] >= 4
    return np.where(good[lab], 255, 0).astype(np.uint8), sep


def extract_lines(photo: Image.Image, min_line_height: int = 20, debug: dict | None = None,
                  keep_pen_on_ruling: bool = False, keep_words: bool = False):
    """Notebook photo (page or strip) -> list of clean single-line images.

    1. resize to a working width, flatten lighting (divide by blurred background)
    2. binarise; find ruled lines, margin lines and page edges, including the short
       pieces of a ruled line that touch letters, and erase them
    3. repair letter strokes that were cut where they crossed a ruled line
    4. drop specks and blobs touching the left/right border (page curl, binding)
    5. cut text lines by horizontal projection; give each ink blob to one line

    keep_pen_on_ruling: use colour to give back pen strokes erased with the ruled line under them
    (letters written ON the line otherwise lose their bottoms: "box" -> "hox").
    keep_words: do not take a short word far from the next one for dirt. Only for a photo without dirt.
    """
    upright = ImageOps.exif_transpose(photo)
    gray = np.array(upright.convert("L"))
    scale = float(np.clip(1800 / gray.shape[1], 0.4, 4.0))
    gray = cv2.resize(gray, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    h, w = gray.shape
    rgb = None
    if keep_pen_on_ruling:
        rgb = cv2.resize(np.array(upright.convert("RGB")), (w, h),
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    norm = cv2.divide(gray, bg, scale=255)
    binv = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # deskew: rotate so the ruled lines are exactly horizontal
    angle = _ruling_angle(binv)
    if abs(angle) > 0.05:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        norm = cv2.warpAffine(norm, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
        if rgb is not None:
            rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        binv = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # horizontal ruling: long runs, plus short collinear pieces next to them
    h_long = cv2.morphologyEx(binv, cv2.MORPH_OPEN, _rect(w / 10, 1))
    h_short = cv2.morphologyEx(binv, cv2.MORPH_OPEN, _rect(w / 45, 1))
    h_zone = cv2.dilate(h_long, _rect(w / 3, 5))
    horiz = cv2.bitwise_or(h_long, cv2.bitwise_and(h_short, h_zone))
    # vertical ruling (margin line, page edge)
    v_long = cv2.morphologyEx(binv, cv2.MORPH_OPEN, _rect(1, h * 0.45))
    v_short = cv2.morphologyEx(binv, cv2.MORPH_OPEN, _rect(1, h / 12))
    v_zone = cv2.dilate(v_long, _rect(5, h / 2))
    vert = cv2.bitwise_or(v_long, cv2.bitwise_and(v_short, v_zone))

    h_rule = cv2.bitwise_or(cv2.dilate(horiz, _rect(3, 3)), _hough_ruling(binv))
    # protect letter strokes that cross a horizontal ruled line: pixels in a vertical run
    # longer than a ruled line is thick belong to a letter (T stem, y/g tail), not the line
    crossing = cv2.morphologyEx(binv, cv2.MORPH_OPEN, _rect(1, 11))
    h_rule = cv2.bitwise_and(h_rule, cv2.bitwise_not(crossing))
    ruling = cv2.bitwise_or(h_rule, cv2.dilate(vert, _rect(3, 3)))
    ink = cv2.bitwise_and(binv, cv2.bitwise_not(ruling))
    # repair strokes cut by a horizontal ruled line (vertical closing inside the ruling band)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _rect(1, 9))
    ink = cv2.bitwise_or(ink, cv2.bitwise_and(closed, ruling))
    pen_sep = None
    if rgb is not None:
        back, pen_sep = _pen_on_ruling(rgb, binv, ink, ruling)
        ink = cv2.bitwise_or(ink, back)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_side = x <= 2 or x + bw >= w - 2
        flat = (bh <= 4 and bw > 25) or (bh <= 12 and bw >= 40 and bw >= 6 * bh)  # ruling / curl sliver
        keep[i] = area >= 15 and not touches_side and not flat
    # drop marks much paler than the real ink (page-curl shading, faint ruling remnants)
    mean_val = np.bincount(labels.ravel(), weights=norm.ravel(), minlength=n) / np.maximum(stats[:, 4], 1)
    if keep.any():
        big = keep & (stats[:, 4] >= np.percentile(stats[keep, 4], 50))
        ink_level = np.median(mean_val[big]) if big.any() else np.median(mean_val[keep])
        keep &= mean_val <= ink_level + 0.45 * (255 - ink_level)
    # drop margin dashes / page-curl marks across the whole image before cutting lines
    survivors = list(np.where(keep)[0])
    if not keep_words:                                # a word that sticks out of all the lines looks the same
        survivors = _trim_isolated_ends(survivors, stats, w)
    keep[:] = False
    keep[survivors] = True
    ink = np.where(keep[labels], 255, 0).astype(np.uint8)

    proj = (ink > 0).sum(axis=1).astype(float)
    proj = np.convolve(proj, np.ones(7) / 7, mode="same")
    on = proj > max(2.0, 0.05 * proj.max())
    bands, start = [], None
    for y, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            bands.append([start, y]); start = None
    merged = []
    for b in bands:                                   # only bridge tiny gaps (broken projection)
        if merged and b[0] - merged[-1][1] <= 3:
            merged[-1][1] = b[1]
        else:
            merged.append(b)
    merged = [s for b in merged for s in _split_at_valleys(b, proj, min_line_height)]
    merged = [b for b in merged if b[1] - b[0] >= min_line_height]

    # Each line gets a pixel mask. A blob goes to the line whose CORE (x-height zone)
    # it overlaps most, so a "g" descender or "h" ascender stays with its own line.
    # A blob touching two cores (strokes of neighbouring lines that touch) is cut at the
    # boundary between them. Blobs far from every core (specks) are dropped.
    masks = [np.zeros((h, w), bool) for _ in merged]
    if merged:
        cores = []
        core_rows = np.full(h, -1)
        for k, (a, b) in enumerate(merged):
            seg = proj[a:b]
            core = np.where(seg >= 0.5 * seg.max())[0]
            cores.append((a + core.min(), a + core.max() + 1))
            core_rows[cores[-1][0]:cores[-1][1]] = k
        bounds = [(cores[k][1] + cores[k + 1][0]) // 2 for k in range(len(cores) - 1)]
        for i in np.where(keep)[0]:
            x, y, bw, bh, _ = stats[i]
            comp = labels[y:y + bh, x:x + bw] == i
            rows = np.where(comp.any(axis=1))[0] + y
            hits = np.bincount(core_rows[rows][core_rows[rows] >= 0], minlength=len(merged))
            touched = [k for k in range(len(merged)) if hits[k] >= 0.6 * (cores[k][1] - cores[k][0])]
            if len(touched) >= 2:                             # touching strokes -> cut by row
                for k in touched:
                    top = bounds[k - 1] if k > 0 else 0
                    bot = bounds[k] if k < len(bounds) else h
                    sub = comp.copy()
                    sub[:max(0, top - y)] = False
                    sub[max(0, bot - y):] = False
                    masks[k][y:y + bh, x:x + bw] |= sub
                continue
            if hits.sum():
                k = int(hits.argmax())
            else:                                             # i-dots, commas: keep if close
                dist = [min(abs(cents[i][1] - c0), abs(cents[i][1] - c1)) for c0, c1 in cores]
                k = int(np.argmin(dist))
                if dist[k] > 0.8 * (cores[k][1] - cores[k][0]):
                    continue
            masks[k][y:y + bh, x:x + bw] |= comp

    clean = np.where(ink > 0, np.minimum(norm, 200), 255).astype(np.uint8)
    lines, boxes = [], []
    for k, (y0, y1) in enumerate(merged):
        ids = [i for i in np.unique(labels[masks[k]]) if i and keep[i]]
        ids = _trim_isolated_ends(ids, stats, w, core_h=cores[k][1] - cores[k][0], keep_words=keep_words)
        tall = [i for i in ids if stats[i][3] >= 0.3 * (y1 - y0)]
        if len(tall) < 3:                                             # not real text
            continue
        mask = masks[k] & np.isin(labels, ids)
        ys, xs = np.where(mask)
        if xs.max() - xs.min() < 0.08 * w:
            continue
        pad = 10
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
        yy0, yy1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
        crop = np.where(mask[yy0:yy1, x0:x1], clean[yy0:yy1, x0:x1], 255).astype(np.uint8)
        lines.append(Image.fromarray(crop).convert("RGB"))
        boxes.append({"x0": int(x0), "y0": int(yy0), "x1": int(x1), "y1": int(yy1),
                      "core": [int(cores[k][0]), int(cores[k][1])]})
    if debug is not None:
        # boxes are in working coordinates (page resized to width w)
        debug.update(pen_sep=pen_sep, norm=norm, ink=ink, ruling=ruling, bands=merged, boxes=boxes, width=w, height=h)
    return lines
