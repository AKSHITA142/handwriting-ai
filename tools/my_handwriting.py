"""The main pipeline from the terminal: your handwriting on notebook pages. Nothing is deployed.

1. Once per person: 3-4 small samples from a photo of the handwriting. One is recommended; look at samples.png.

    .venv/bin/modal run tools/my_handwriting.py::samples --photo photo.jpg --me debug_out/me

   The photo's lines are read automatically into lines.txt: Qwen3-VL reads the whole page on Modal (its first run
   downloads 9 GB there), TrOCR the lines Qwen has no words for. Only TrOCR, as before: --reader trocr. If a line is wrong there, correct it and run the
   same command again: Eruku copies better when it is told exactly what the lines say.
   To try other lines of the photo: --use "4+5,6+7"

2. For every text (--pick is remembered; without any --pick the recommended sample is used):

    .venv/bin/modal run tools/my_handwriting.py::page --me debug_out/me --pick A --text-file text.txt

   Writes page_1.png ..., pages.pdf, eruku.png (what Eruku wrote) and ballpoint.png (the same in blue ink) to
   debug_out/me/pages. The blue ink is ml/handwriting/ballpoint.py.
   On your own notebook: --paper blank_page.jpg, any photo of an empty page. It is cropped and straightened
   (page.png); the heading goes in the middle, numbers and bullets left of the margin line (ml/own_page).
   The earlier pens, kept as a backup: --pen old (tracing) and --pen new (gentler tracing)
   Pages from an eruku.png that is already there, without the GPU: tools/ballpoint.py
   If a word came out badly: run it again with another --seed.
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modal  # noqa: E402

from server.modal_app import DATA, MODELS, data_vol, jobs_dict, models_vol, page_image, writer_image  # noqa: E402

app = modal.App("handwriting-main")


@app.function(image=page_image, gpu="T4", volumes={MODELS: models_vol}, timeout=15 * 60)
def read_page_remote(photo) -> list[str]:
    """The written lines of the whole photo, read by Qwen3-VL."""
    from ml.handwriting.read_page import PageReader
    from server.jobs import JobStore

    t0 = time.time()
    try:
        reader = PageReader()
        models_vol.commit()                          # keep the downloaded model for the next run
        return reader.read(photo)
    finally:
        JobStore(jobs_dict).add_gpu_seconds("reader", time.time() - t0, idle=False)   # counts toward the cap


@app.function(image=writer_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=15 * 60)
def write_remote(cases: list[tuple], texts: list[str], seed: int) -> list[list]:
    """cases = [(lines of the photo to copy, what they say)] -> for each: Eruku's picture of every text."""
    from transformers import AutoModel

    from ml.generate.eruku_fast import FastEruku
    from ml.handwriting.writer import write
    from server.jobs import JobStore

    t0 = time.time()
    try:
        fe = FastEruku(AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True)
                       .to("cuda").eval())
        return [write(fe, given, says, texts, seed) for given, says in cases]
    finally:
        JobStore(jobs_dict).add_gpu_seconds("writer", time.time() - t0, idle=False)   # counts toward the cap


@lru_cache(maxsize=1)
def reading_model():
    from transformers.utils import logging

    from ml.handwriting.trace import WordReader

    logging.set_verbosity_error()
    return WordReader()


def stop(why: str):
    raise SystemExit(f"\nStopped: {why}")


def parse_pairs(use: str, count: int) -> list[tuple[int, ...]]:
    try:
        pairs = [tuple(int(n) - 1 for n in u.split("+")) for u in use.split(",")]
    except ValueError:
        stop(f'--use "{use}" should look like "4+5,6+7"')
    if any(not 0 <= i < count for p in pairs for i in p):
        stop(f"--use {use}: the photo has lines 1 to {count}")
    return pairs


def read_lines(me: Path, lines: list, photo, by: str = "qwen") -> list[str]:
    """lines.txt if it fits the photo (it may have been corrected by hand), else read by the reading models."""
    f = me / "lines.txt"
    if f.exists():
        says = [ln.strip() for ln in f.read_text().split("\n") if ln.strip()]
        if len(says) != len(lines):
            stop(f"{f} has {len(says)} lines but the photo has {len(lines)}: correct it, or delete it to read again")
        return says
    from ml.handwriting.lines import tidy

    reader = reading_model()
    says = [tidy(reader.read(im)) for im in lines]
    if by == "qwen":
        from ml.handwriting.read_page import better_words
        try:
            page = read_page_remote.remote(photo)
        except Exception as e:                       # the samples can still be made, with TrOCR's words
            print(f"Qwen3-VL could not read the photo ({type(e).__name__}: {e}); TrOCR's words are used")
            page = []
        says, left = better_words(says, page)
        if page and left:
            print("Read by TrOCR only, Qwen3-VL has no line like it: line", *[i + 1 for i in left])
    f.write_text("\n".join(says) + "\n")
    return says


@app.local_entrypoint()
def samples(photo: str, me: str, use: str = "", seed: int = 0, reader: str = "qwen"):
    from ml.handwriting import choose
    from ml.handwriting.lines import SAMPLE_TEXT, case, pairs_to_try, sample_sheet
    from ml.handwriting.photo import load, written_lines

    if reader not in ("qwen", "trocr"):
        stop(f"--reader {reader}: choose qwen or trocr")
    folder, src = Path(me).expanduser(), Path(photo).expanduser()
    if not src.exists():
        stop(f"there is no photo {src}")
    picture = load(src)
    lines, blue = written_lines(picture)
    if not lines:
        stop("no handwriting found in the photo; take it from straight above, in good light")
    (folder / "lines").mkdir(parents=True, exist_ok=True)
    for old in (folder / "lines").glob("line_*.png"):
        old.unlink()
    for i, im in enumerate(lines, 1):
        im.save(folder / "lines" / f"line_{i}.png")
    print(f"{len(lines)} lines found" + ("" if blue else " (no blue pen seen: ruled lines may stay in the picture)"))
    says = read_lines(folder, lines, picture, reader)
    print("The photo says (correct lines.txt and run again if this is wrong):",
          *[f"{i}. {s}" for i, s in enumerate(says, 1)], sep="\n   ")
    if use:
        pairs = parse_pairs(use, len(lines))
    else:
        real = choose.written(lines, says)
        if len(real) < len(lines):
            print("Not used, does not look like writing: line", *[i + 1 for i in range(len(lines)) if i not in real])
        pairs = [tuple(real[i] for i in p) for p in pairs_to_try([lines[i] for i in real])]
    done = write_remote.remote([case(lines, says, p) for p in pairs], SAMPLE_TEXT, seed)
    names = [chr(65 + k) for k in range(len(pairs))]
    top, scores = choose.best(done, reading_model())
    titles = [f"{n}   (lines {'+'.join(str(i + 1) for i in p)})" + ("   recommended" if k == top else "")
              for k, (n, p) in enumerate(zip(names, pairs))]
    sample_sheet(done, titles).save(folder / "samples.png")
    (folder / "me.json").write_text(json.dumps({"samples": dict(zip(names, pairs)), "recommended": names[top],
                                               "pick": None}, indent=2))
    print("Scores, lower is better:", *[f"{n} {s.total:.2f}" for n, s in zip(names, scores)])
    print(f"\nRecommended: {names[top]}. Look at {folder / 'samples.png'}; choose another with --pick if you like it more")


@app.local_entrypoint()
def page(me: str, text_file: str, pick: str = "", seed: int = 0, out: str = "", pen: str = "ballpoint",
         paper: str = ""):
    from PIL import Image

    from ml.layout.compose import save_pdf
    from ml.handwriting.lines import case, stack, text_lines
    from ml.handwriting import ballpoint
    from ml.handwriting.document import eruku_lines, parts_of
    from ml.handwriting.page import make_pages
    from ml.handwriting.photo import load
    from ml.own_page.place import write_on
    from ml.own_page.scan import PageProblem, scan

    if pen not in ("ballpoint", "old", "new"):
        stop(f"--pen {pen}: choose ballpoint, old or new")
    if paper and pen != "ballpoint":
        stop("--paper works with the ballpoint pen only")
    folder = Path(me).expanduser()
    if not (folder / "me.json").exists():
        stop(f"no samples in {folder} yet: run ::samples first")
    info = json.loads((folder / "me.json").read_text())
    chosen = pick.upper() or info["pick"]
    pick = chosen or info.get("recommended")
    if pick not in info["samples"]:
        stop(f"choose a sample with --pick ({', '.join(info['samples'])})")
    text = Path(text_file).expanduser().read_text()
    paragraphs, parts = text_lines(text), parts_of(text)
    if not paragraphs or not parts:
        stop(f"{text_file} is empty")
    says = [ln.strip() for ln in (folder / "lines.txt").read_text().split("\n") if ln.strip()]
    lines = [Image.open(folder / "lines" / f"line_{i}.png").convert("RGB") for i in range(1, len(says) + 1)]
    (folder / "me.json").write_text(json.dumps({**info, "pick": chosen}, indent=2))

    target = Path(out).expanduser() if out else folder / "pages"
    target.mkdir(parents=True, exist_ok=True)
    texts = eruku_lines(parts) if paper else [t for p in paragraphs for t in p]
    if paper:                                        # before the GPU starts
        try:
            own = scan(load(Path(paper).expanduser()))
        except (PageProblem, FileNotFoundError) as e:
            stop(f"--paper {paper}: {e}")
        own.image.save(target / "page.png")
        print(f"Your page: {own.lines} lines, {'with' if own.margin else 'no'} margin line -> {target / 'page.png'}")
    used = info["samples"][pick]
    print(f"Reference: sample {pick} ({'chosen by you' if chosen else 'recommended'}), lines "
          f"{'+'.join(str(i + 1) for i in used)} of the photo:", *[f"{i + 1}. {says[i]}" for i in used], sep="\n   ")
    print(f"To use another one: --pick {' or '.join(n for n in info['samples'] if n != pick)}")
    print(f"Eruku writes {len(texts)} lines like sample {pick} ...")
    images = write_remote.remote([case(lines, says, info["samples"][pick])], texts, seed)[0]
    (target / "eruku.png").write_bytes(stack(images))
    print("Blue pen and pages ...")
    try:
        if paper:
            pages, rows = write_on(own, images, parts)
            (target / "ballpoint.png").unlink(missing_ok=True)       # of an earlier run on our paper
        elif pen == "ballpoint":
            pages, rows, blue = ballpoint.make_pages(images, paragraphs)
            (target / "ballpoint.png").write_bytes(ballpoint.png(blue))
        else:
            pages, rows = make_pages(images, paragraphs, reading_model(), pen)
            (target / "ballpoint.png").unlink(missing_ok=True)       # of an earlier run with the other pen
    except ValueError as e:
        stop(f"{e}. Try again with --seed {seed + 1}")
    for old in target.glob("page_[0-9]*.png"):
        old.unlink()
    for n, p in enumerate(pages, 1):
        p.save(target / f"page_{n}.png")
    save_pdf(pages, target / "pages.pdf")
    print(*rows, sep="\n   ")
    print(f"\n{len(pages)} page(s): {target / 'pages.pdf'}")
