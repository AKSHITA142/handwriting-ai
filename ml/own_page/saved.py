"""Keep a scanned page in a folder: page.jpg, thumb.jpg, page.json.

page.json also has what the old pipeline reads (ml/layout/custom_page.py), so a page works with both.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.layout.compose import A4, Template
from ml.layout.custom_page import save_custom_page
from ml.own_page.scan import W, Page


def save_page(folder: Path, page: Page) -> dict:
    k = A4[0] / W
    rows = [round(y * k) for y in page.rows]
    t = Template("custom", rule_gap=round(float(np.median(np.diff(rows)))), top=rows[0], bottom=max(0, A4[1] - rows[-1]),
                 margin_x=round(page.left * k), right=round(.05 * A4[0]), rules=False, margin_line=page.margin,
                 rows=rows, background=page.image)
    info = {"ruled": page.lines > 0, "lines": page.lines, "margin": page.margin}
    save_custom_page(folder, t, info)
    f = folder / "page.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "scan": {"rows": page.rows, "left": page.left}}))
    return info


def load_page(folder: Path) -> Page | None:
    """None: a page from before the scan."""
    m = json.loads((folder / "page.json").read_text())
    if "scan" not in m:
        return None
    return Page(Image.open(folder / "page.jpg").convert("RGB"), m["scan"]["rows"], m["scan"]["left"],
                m["info"]["margin"], m["info"]["lines"])
