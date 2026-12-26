"""Only clean the photo of a blank notebook page, to see what the pipeline makes of it (no GPU, a few seconds):

    .venv/bin/python tools/own_page.py photo.jpg --out debug_out/my_page

Writes page.png: only the page, straight, without shadows. To write on it: tools/my_handwriting.py::page --paper photo.jpg
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.handwriting.photo import load  # noqa: E402
from ml.own_page.scan import PageProblem, scan  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Clean the photo of a blank notebook page")
    ap.add_argument("photo")
    ap.add_argument("--out", default="debug_out/my_page")
    a = ap.parse_args()
    try:
        page = scan(load(Path(a.photo).expanduser()))
    except PageProblem as e:
        sys.exit(f"Not usable: {e}")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    page.image.save(out / "page.png")
    print(f"Page: {f'{page.lines} lines' if page.lines else 'no printed lines'}, "
          f"{'margin line found' if page.margin else 'no margin line, a left space is kept'} -> {out / 'page.png'}")
