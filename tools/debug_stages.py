"""Show every stage of one handwriting line, to find where strokes break or fade.

Runs on a laptop CPU (no GPU): give it an image Eruku already made (e.g. the profile's sample.png).

  python tools/debug_stages.py --profile <profile dir> --raw <eruku line.png> --text "<its text>" \
      [--photo <notebook photo.jpg> --line 0] [--template ruled] --out debug_out

Writes to --out:
  sheet.png       all stages stacked, same height, with numbers   (compare top to bottom)
  sheet_zoom.png  the first part of each stage, enlarged with hard pixels (see single-pixel gaps)
  one PNG per stage + stats.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageOps  # noqa: E402

from ml.debug.stages import contact_sheet, save_stages, trace_generated, trace_reference  # noqa: E402
from ml.style.profile import load_profile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="profile folder (has profile.json)")
    ap.add_argument("--raw", required=True, help="a line image made by Eruku")
    ap.add_argument("--text", required=True, help="the text of that line")
    ap.add_argument("--photo", help="a notebook photo, to also show the reference stages 1-4")
    ap.add_argument("--line", type=int, default=0, help="which line of --photo")
    ap.add_argument("--template", default="ruled")
    ap.add_argument("--zoom", default="0,0.3", help="part of the line to enlarge, as fractions")
    ap.add_argument("--out", default="debug_out")
    a = ap.parse_args()

    profile = load_profile(Path(a.profile) / "profile.json")
    stages = []
    if a.photo:
        stages += trace_reference(ImageOps.exif_transpose(Image.open(a.photo)), a.line)
    stages += trace_generated(Image.open(a.raw), a.text, profile, a.template)

    out = Path(a.out)
    stats = save_stages(stages, out)
    line_stages = [s for s in stages if not s[0].startswith(("1 ", "2 "))]   # whole page/photo: too big to stack
    contact_sheet(line_stages).save(out / "sheet.png")
    za, zb = (float(v) for v in a.zoom.split(","))
    z = (za, zb)
    contact_sheet(line_stages, height=260, zoom_crop=z).save(out / "sheet_zoom.png")
    w = max(len(k) for k in stats)
    print(f"{'stage':<{w}}  darkest  ink-median  visible-ink  too-faint  pieces")
    for k, s in stats.items():
        print(f"{k:<{w}}  {s['darkest']:>7}  {s['ink_median']:>10}  {s['visible_ink_px']:>11}  "
              f"{s['faint_px']:>9}  {s['pieces']:>6}")
    print(f"\nwrote {out}/sheet.png, sheet_zoom.png and one PNG per stage")


if __name__ == "__main__":
    main()
