"""Notebook pages from a picture Eruku already wrote: blue ballpoint ink, no GPU, a few seconds.

    .venv/bin/python tools/ballpoint.py --eruku debug_out/me/pages/eruku.png --text-file text.txt --out debug_out/me/again

Writes page_1.png ..., pages.pdf, eruku.png and ballpoint.png (the blue writing before the page).
The whole way from a photo to the pages is tools/my_handwriting.py, with the same ink.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.my_handwriting import stop  # noqa: E402


def paragraphs_of(text_file: str) -> list[list[str]]:
    from ml.handwriting.lines import text_lines

    f = Path(text_file).expanduser()
    if not f.exists():
        stop(f"there is no text {f}")
    return text_lines(f.read_text()) or stop(f"{f} is empty")


def finish(images: list, paragraphs: list[list[str]], target: Path) -> None:
    """Eruku's lines -> blue ballpoint -> pages, all saved in target."""
    from ml.handwriting.ballpoint import make_pages, png
    from ml.handwriting.lines import stack
    from ml.layout.compose import save_pdf

    target.mkdir(parents=True, exist_ok=True)
    (target / "eruku.png").write_bytes(stack(images))
    try:
        pages, rows, blue = make_pages(images, paragraphs)
    except ValueError as e:
        stop(str(e))
    (target / "ballpoint.png").write_bytes(png(blue))
    for old in target.glob("page_[0-9]*.png"):
        old.unlink()
    for n, p in enumerate(pages, 1):
        p.save(target / f"page_{n}.png")
    save_pdf(pages, target / "pages.pdf")
    print(*rows, sep="\n   ")
    print(f"\n{len(pages)} page(s): {target / 'pages.pdf'}")


def main() -> None:
    from PIL import Image

    from ml.handwriting.ballpoint import split_sheet

    p = argparse.ArgumentParser(description="Eruku's picture -> blue ballpoint -> notebook pages")
    p.add_argument("--eruku", required=True)
    p.add_argument("--text-file", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    paragraphs = paragraphs_of(a.text_file)
    try:
        images = split_sheet(Image.open(Path(a.eruku).expanduser()), sum(map(len, paragraphs)))
    except (OSError, ValueError) as e:
        stop(str(e))
    finish(images, paragraphs, Path(a.out).expanduser())


if __name__ == "__main__":
    main()
