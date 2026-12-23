"""The main pipeline from the terminal: your handwriting on notebook pages. Nothing is deployed.

1. Once per person: 3-4 small samples from a photo of the handwriting. Look at samples.png, pick the best.

    .venv/bin/modal run tools/my_handwriting.py::samples --photo photo.jpg --me debug_out/me

   The photo's lines are read automatically into lines.txt. If a line is wrong there, correct it and run the
   same command again: Eruku copies better when it is told exactly what the lines say.
   To try other lines of the photo: --use "4+5,6+7"

2. For every text (--pick is remembered, so it is needed only the first time):

    .venv/bin/modal run tools/my_handwriting.py::page --me debug_out/me --pick A --text-file text.txt

   Writes page_1.png ..., pages.pdf, eruku.png (what Eruku wrote) and ballpoint.png (the same in blue ink) to
   debug_out/me/pages. The blue ink is ml/handwriting/ballpoint.py.
   The earlier pens, kept as a backup: --pen old (tracing) and --pen new (gentler tracing)
   Pages from an eruku.png that is already there, without the GPU: tools/ballpoint.py
   If a word came out badly: run it again with another --seed.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modal  # noqa: E402

from server.modal_app import DATA, MODELS, data_vol, jobs_dict, models_vol, writer_image  # noqa: E402

app = modal.App("handwriting-main")


def failed(line, text: str) -> bool:
    """Eruku did not finish the line, or fewer words can be seen than it should have."""
    import numpy as np

    from ml.handwriting.lines import drop_specks
    from ml.handwriting.trace import word_cuts

    if not line.stopped:
        return True
    try:
        word_cuts(np.array(drop_specks(line.image, text).convert("L"))[:64], text)
    except ValueError:
        return True
    return False


def halves(text: str) -> list[str]:
    words = text.split()
    k = len(words) // 2
    return [" ".join(words[:k]), " ".join(words[k:])] if k else [text]


def side_by_side(parts: list, gap: int = 34):
    """Parts of one line -> the line, with a normal space between the words."""
    import numpy as np
    from PIL import Image

    if len(parts) == 1:
        return parts[0]
    cut = []
    for o in parts:
        g = np.array(o.image.convert("L"))
        xs = np.flatnonzero((g < 200).any(0))
        cut.append(g[:, xs[0]:xs[-1] + 1] if len(xs) else g)
    h = max(g.shape[0] for g in cut)
    cut = [np.pad(g, ((0, h - g.shape[0]), (gap, 0)), constant_values=255) for g in cut]
    parts[0].image, parts[0].stopped = Image.fromarray(np.concatenate(cut, 1)), all(o.stopped for o in parts)
    return parts[0]


@app.function(image=writer_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=15 * 60)
def write_remote(cases: list[tuple], texts: list[str], seed: int) -> list[list]:
    """cases = [(lines of the photo to copy, what they say)] -> for each: Eruku's picture of every text."""
    import torch
    from transformers import AutoModel

    import ml.generate.eruku_fast as ef
    from server.jobs import JobStore

    t0 = time.time()
    ef.MAX_REF_WIDTH = 10_000                             # both lines side by side, not shortened
    try:
        fe = ef.FastEruku(AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True)
                          .to("cuda").eval())
        out = []
        for given, says in cases:
            torch.manual_seed(seed)
            style, done = fe.style_latents(given), []
            for k in range(0, len(texts), 6):
                done += fe.generate(style, texts[k:k + 6], style_text=says)
            for again in range(1, 4):                     # a line that ran away or broke off is written again
                bad = [i for i, o in enumerate(done) if failed(o, texts[i])]
                if not bad:
                    break
                print(f"written again: {[texts[i] for i in bad]}")
                torch.manual_seed(seed + 1000 * again)
                style = fe.style_latents(given)           # a fresh look at the same sample; the old one fails again
                parts = [halves(texts[i]) if again == 3 else [texts[i]] for i in bad]      # last try: in two halves
                flat = [t for p in parts for t in p]
                new = []
                for k in range(0, len(flat), 6):
                    new += fe.generate(style, flat[k:k + 6], style_text=says)
                for i, p in zip(bad, parts):
                    done[i] = side_by_side(new[:len(p)])
                    new = new[len(p):]
            out.append([o.image for o in done])
        return out
    finally:
        JobStore(jobs_dict).add_gpu_seconds("writer", time.time() - t0, idle=False)   # counts toward the cap


def reading_model():
    from transformers.utils import logging

    from ml.handwriting.trace import WordReader

    logging.set_verbosity_error()
    return WordReader()


def stop(why: str):
    raise SystemExit(f"\nStopped: {why}")


def case(lines: list, says: list[str], pair) -> tuple:
    from ml.handwriting.lines import join_lines

    given = join_lines([lines[i] for i in pair]).convert("RGB") if len(pair) > 1 else lines[pair[0]]
    return given, " ".join(says[i] for i in pair)


def parse_pairs(use: str, count: int) -> list[tuple[int, ...]]:
    try:
        pairs = [tuple(int(n) - 1 for n in u.split("+")) for u in use.split(",")]
    except ValueError:
        stop(f'--use "{use}" should look like "4+5,6+7"')
    if any(not 0 <= i < count for p in pairs for i in p):
        stop(f"--use {use}: the photo has lines 1 to {count}")
    return pairs


def read_lines(me: Path, lines: list) -> list[str]:
    """lines.txt if it fits the photo (it may have been corrected by hand), else read by the reading model."""
    f = me / "lines.txt"
    if f.exists():
        says = [ln.strip() for ln in f.read_text().split("\n") if ln.strip()]
        if len(says) != len(lines):
            stop(f"{f} has {len(says)} lines but the photo has {len(lines)}: correct it, or delete it to read again")
        return says
    reader = reading_model()
    says = [re.sub(r"\s+([.,;:!?)])", r"\1", reader.read(im)) or "?" for im in lines]
    f.write_text("\n".join(says) + "\n")
    return says


@app.local_entrypoint()
def samples(photo: str, me: str, use: str = "", seed: int = 0):
    from ml.handwriting.lines import SAMPLE_TEXT, pairs_to_try, sample_sheet
    from ml.handwriting.photo import load, written_lines

    folder, src = Path(me).expanduser(), Path(photo).expanduser()
    if not src.exists():
        stop(f"there is no photo {src}")
    lines, blue = written_lines(load(src))
    if not lines:
        stop("no handwriting found in the photo; take it from straight above, in good light")
    (folder / "lines").mkdir(parents=True, exist_ok=True)
    for old in (folder / "lines").glob("line_*.png"):
        old.unlink()
    for i, im in enumerate(lines, 1):
        im.save(folder / "lines" / f"line_{i}.png")
    print(f"{len(lines)} lines found" + ("" if blue else " (no blue pen seen: ruled lines may stay in the picture)"))
    says = read_lines(folder, lines)
    print("The photo says (correct lines.txt and run again if this is wrong):",
          *[f"{i}. {s}" for i, s in enumerate(says, 1)], sep="\n   ")
    pairs = parse_pairs(use, len(lines)) if use else pairs_to_try(lines)
    done = write_remote.remote([case(lines, says, p) for p in pairs], SAMPLE_TEXT, seed)
    names = [chr(65 + k) for k in range(len(pairs))]
    titles = [f"{n}   (lines {'+'.join(str(i + 1) for i in p)})" for n, p in zip(names, pairs)]
    sample_sheet(done, titles).save(folder / "samples.png")
    (folder / "me.json").write_text(json.dumps({"samples": dict(zip(names, pairs)), "pick": None}, indent=2))
    print(f"\nLook at {folder / 'samples.png'} and choose {', '.join(names)}")


@app.local_entrypoint()
def page(me: str, text_file: str, pick: str = "", seed: int = 0, out: str = "", pen: str = "ballpoint"):
    from PIL import Image

    from ml.layout.compose import save_pdf
    from ml.handwriting.lines import stack, text_lines
    from ml.handwriting import ballpoint
    from ml.handwriting.page import make_pages

    if pen not in ("ballpoint", "old", "new"):
        stop(f"--pen {pen}: choose ballpoint, old or new")
    folder = Path(me).expanduser()
    if not (folder / "me.json").exists():
        stop(f"no samples in {folder} yet: run ::samples first")
    info = json.loads((folder / "me.json").read_text())
    pick = pick.upper() or info["pick"]
    if pick not in info["samples"]:
        stop(f"choose a sample with --pick ({', '.join(info['samples'])})")
    paragraphs = text_lines(Path(text_file).expanduser().read_text())
    if not paragraphs:
        stop(f"{text_file} is empty")
    says = [ln.strip() for ln in (folder / "lines.txt").read_text().split("\n") if ln.strip()]
    lines = [Image.open(folder / "lines" / f"line_{i}.png").convert("RGB") for i in range(1, len(says) + 1)]
    (folder / "me.json").write_text(json.dumps({**info, "pick": pick}, indent=2))

    texts = [t for p in paragraphs for t in p]
    print(f"Eruku writes {len(texts)} lines like sample {pick} ...")
    images = write_remote.remote([case(lines, says, info["samples"][pick])], texts, seed)[0]
    target = Path(out).expanduser() if out else folder / "pages"
    target.mkdir(parents=True, exist_ok=True)
    (target / "eruku.png").write_bytes(stack(images))
    print("Blue pen and pages ...")
    try:
        if pen == "ballpoint":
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
