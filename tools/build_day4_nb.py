"""Builds notebooks/day4_content_extraction.ipynb (run from the project root: python tools/build_day4_nb.py <out>)."""
import json
import sys
from pathlib import Path

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip("\n")})


ML_FILES = sorted(str(p) for p in Path("ml").rglob("*.py"))
SOURCES = {p: Path(p).read_text() for p in ML_FILES}

md(r"""
# Day 4: content extraction (what the user wants written)

Every input becomes the same list of **blocks** (heading / paragraph / bullet, plus table / math / diagram kept for v2–v4):

| Input | Tool | GPU |
|---|---|---|
| pasted text | rules only | no |
| digital PDF (has selectable text) | pdfplumber | no |
| scanned PDF page, photo, screenshot | PaddleOCR-VL (Apache-2.0) | yes |

This notebook does **not** load Eruku. PaddleOCR-VL needs newer libraries than Eruku, so in the app it will run as a separate service.

### Before you run
1. Make a new Kaggle dataset called **day4-content** and upload:
   - **1–2 digital PDFs**: e.g. a chapter PDF from NCERT or any notes PDF where you can select the text
   - **2–4 phone photos** of printed pages (a textbook page, printed notes). Take them like a normal student would: a bit tilted, in room light
   - optional: a **screenshot** of a web page, and a **photo of someone's handwritten notes**
2. Add the dataset, set **GPU T4** and **Internet On**, then **Run All**. The first run downloads about 2 GB and takes about 10 minutes.
""")

code(r"""
# Cell 1: install (PaddlePaddle GPU + PaddleOCR-VL + PDF tools)
# PaddleOCR-VL runs on Paddle. PaddleX still *imports* torch if it finds one, and Kaggle's GPU torch
# clashes with Paddle's NCCL library. Fix: delete Kaggle's torch folder and install the small CPU-only
# torch, which has no NCCL at all. This notebook never uses torch for computing anything.
import sys, os, glob, shutil, subprocess, importlib.util
PY = sys.executable
spec = importlib.util.find_spec("torch")
if spec:
    for loc in list(spec.submodule_search_locations or []):
        parent = os.path.dirname(loc)
        for d in [loc] + glob.glob(os.path.join(parent, "torch-*.dist-info")):
            print("removing", d); shutil.rmtree(d, ignore_errors=True)
!{PY} -m pip install -q paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
!{PY} -m pip install -q "nvidia-nccl-cu12==2.25.1"
!{PY} -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
!{PY} -m pip install -q -U "paddleocr[doc-parser]>=3.6.0" pdfplumber pypdfium2 pypdf pillow-heif reportlab

# check in separate processes (a failed import here can't break this notebook)
for name, test in [("torch", "import torch; print(torch.__version__, '(CPU-only is correct here)')"),
                   ("paddle", "import paddle; print(paddle.__version__, paddle.device.is_compiled_with_cuda())"),
                   ("paddleocr", "from paddleocr import PaddleOCRVL; print('ok')")]:
    r = subprocess.run([PY, "-c", test], capture_output=True, text=True)
    print(f"{name:10s}", (r.stdout.strip() or (r.stderr.strip().splitlines() or ["no output"])[-1]))
""")

code(r"""
# Cell 2: write the project's ml/ package and import it
import os, sys, glob, json, time, textwrap, zipfile, difflib, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

SOURCES = """ + repr(SOURCES) + r"""
ROOT = Path("/kaggle/working/project")
for rel, src in SOURCES.items():
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src)
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from ml.content.extract import extract, render_pdf_pages, IMAGE_EXT
from ml.content.blocks import blocks_to_text
from ml.layout.planner import plan_lines

OUT = Path("/kaggle/working/day4"); OUT.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in Path("/kaggle/input").rglob("*") if p.is_file())
PDFS = [str(p) for p in files if p.suffix.lower() == ".pdf"]
IMAGES = [str(p) for p in files if p.suffix.lower() in IMAGE_EXT][:8]
TXTS = [str(p) for p in files if p.suffix.lower() in (".txt", ".md")]
print(f"found {len(PDFS)} PDF(s), {len(IMAGES)} image(s), {len(TXTS)} text file(s)")
for f in PDFS + IMAGES + TXTS:
    print("  ", f)


def show_blocks(ex, max_chars=160):
    print(ex.summary())
    for n in ex.notes:
        print("   note:", n)
    for b in ex.blocks:
        c = b.content if isinstance(b.content, str) else f"{len(b.content)} rows: {b.content[:2]}"
        print(f"   [{b.kind:9s}] {textwrap.shorten(str(c), max_chars)}")


def save_text(ex, name):
    t = blocks_to_text(ex.writable)
    (OUT / f"{Path(name).stem}.txt").write_text(t)
    return t
""")

md("## A. Pasted text (no model)")

code(r"""
# Cell 3: pasted text, the messy way people really paste it
PASTE = '''Cell Structure
The cell is the basic structural and functional unit
of life. Text copied from a website or PDF often has
hard line breaks in the middle of sentences.

Types of cells:
• Prokaryotic cells have no nucleus and are found in bacteria and archaea, which are single-celled organisms
• Eukaryotic cells have a nucleus
* Plant cells have a cell wall
1. First point
2) Second point

# Fun fact
The ‘powerhouse’ of the cell — the mitochondrion — has its own DNA… and $CO_2$ is released in respiration.'''

paste_ex = ex = extract(text=PASTE)
show_blocks(ex)
print("\n--- text that goes to the handwriting pipeline ---\n")
print(blocks_to_text(ex.writable))
""")

md("## B. Digital PDFs (pdfplumber, no GPU)")

code(r"""
# Cell 4: digital PDFs: blocks, timing, and the text that will be written
digital_results = {}
for path in PDFS:
    print("=" * 100); print(Path(path).name)
    try:
        ex = extract(path=path)
    except Exception as e:
        print("   FAILED:", e); continue
    digital_results[path] = ex
    show_blocks(ex)
    save_text(ex, path)
""")

md("## C. Photos, screenshots, scanned pages (PaddleOCR-VL on GPU)")

code(r"""
# Cell 5: load PaddleOCR-VL once (in the app this happens once when the GPU container starts)
import paddle
print("paddle", paddle.__version__, "| GPU:", paddle.device.is_compiled_with_cuda(), paddle.device.get_device())
from ml.content.ocr_vl import load_pipeline
t0 = time.time()
pipe = load_pipeline()
print(f"loaded in {time.time() - t0:.0f}s")
""")

code(r"""
# Cell 6: every image: what it read, side by side with the photo
image_results = {}
for path in IMAGES:
    t0 = time.time()
    try:
        ex = extract(path=path, ocr_pipeline=pipe)
    except Exception as e:
        print(Path(path).name, "FAILED:", repr(e)); continue
    image_results[path] = ex
    txt = save_text(ex, path)
    fig, (a, b) = plt.subplots(1, 2, figsize=(18, 9), gridspec_kw={"width_ratios": [1, 1.3]})
    a.imshow(ImageOps.exif_transpose(Image.open(path)) if not path.lower().endswith(".heic") else np.zeros((10, 10)))
    a.axis("off"); a.set_title(Path(path).name, loc="left")
    b.axis("off")
    b.text(0, 1, "\n".join(textwrap.fill(p, 95) for p in txt.split("\n"))[:3500], va="top", family="monospace", fontsize=8)
    b.set_title(f"{ex.summary()}", loc="left", fontsize=9)
    plt.tight_layout(); plt.show()
""")

code(r"""
# Cell 7: scanned-PDF path + an accuracy number without typing any ground truth:
# render page 1 of each digital PDF to an image (= a perfect scan), OCR it, and compare with the PDF's real text
scan_rows = []
for path in PDFS[:2]:
    if path not in digital_results or digital_results[path].source != "pdf_digital":
        continue
    img = render_pdf_pages(path, [0], dpi=200)[0]
    scan_pdf = OUT / f"{Path(path).stem}_scan.pdf"
    img.save(scan_pdf)                                     # image-only PDF, no text layer
    ex_scan = extract(path=str(scan_pdf), ocr_pipeline=pipe)
    # ground truth = our digital extraction of the same page (same cleaning, no header/page number/table)
    import pypdf
    w = pypdf.PdfWriter(); w.add_page(pypdf.PdfReader(path).pages[0])
    page1 = OUT / f"{Path(path).stem}_page1.pdf"; w.write(page1)
    words = lambda ex: " ".join(b.content for b in ex.writable).lower().split()
    truth, got = words(extract(path=str(page1))), words(ex_scan)
    sim = difflib.SequenceMatcher(None, truth, got, autojunk=False).ratio()   # word level
    scan_rows.append((Path(path).name, ex_scan.source, round(ex_scan.seconds, 1), round(sim, 3)))
    print("=" * 100); print(Path(path).name, "page 1 as a scan")
    show_blocks(ex_scan)
for r in scan_rows:
    print(f"{r[0]:40s} source={r[1]:12s} {r[2]:6.1f}s  words matching the PDF's own text: {r[3]:.1%}")
""")

md("## D. From blocks to planned notebook lines")

code(r"""
# Cell 8: what the planner makes of one extracted document (bullets get a hanging indent)
sample = next(iter(image_results.values()), None) or next(iter(digital_results.values()), None) or extract(text=PASTE)
plan = plan_lines(blocks_to_text(sample.writable), capacity_px=760, char_w=17.2)   # ~ a real profile
for pl in plan[:40]:
    tag = "H" if pl.is_heading else " "
    print(f"{tag} {' ' * (pl.indent_px // 17)}{pl.text}")
print(f"... {len(plan)} lines -> about {len(plan) / 30:.1f} notebook pages")
""")

code(r"""
# Cell 9: summary + zip (the .txt files can be pasted straight into Day 3's text_to_pdf)
rows = [("pasted text", paste_ex.source, 1, round(paste_ex.seconds, 1))]
for p, e in list(digital_results.items()) + list(image_results.items()):
    rows.append((Path(p).name, e.source, e.pages, round(e.seconds, 1)))
print(f"{'file':40s} {'source':12s} {'pages':>5s} {'seconds':>8s}")
for r in rows:
    print(f"{r[0][:40]:40s} {r[1]:12s} {r[2]:5d} {r[3]:8.1f}")
try:
    import paddle
    print(f"GPU memory peak: {paddle.device.cuda.max_memory_allocated() / 1e9:.1f} GB")
except Exception:
    pass
with zipfile.ZipFile("/kaggle/working/day4_outputs.zip", "w") as z:
    for f in OUT.glob("*.txt"):
        z.write(f, f.name)
print("download: /kaggle/working/day4_outputs.zip")
""")

md(r"""
### What good looks like

| Check | Good |
|---|---|
| Cell 3 | "Cell Structure" and "Fun fact" are headings; 5 bullets; curly quotes, "…" and $CO_2$ become plain `'`, `...`, `CO2` |
| Cell 4 | headings found; page numbers and running headers gone; paragraphs not broken mid-sentence; tables listed as *skipped (v2)* |
| Cell 6 | photo text matches the page almost word for word; headings marked; reading order correct for 2-column pages |
| Cell 7 | text match ≥ 90% (the real PDF text also contains the page number and running header, which we drop on purpose) |
| Speed | digital PDF < 1 s/page; OCR a few seconds per image on T4 |

**If cell 5 fails**: send the error. Also send the three lines cell 1 prints (torch / paddle / paddleocr).

Send screenshots of cells 3, 4, 6 (one or two images), 7 and 9.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
Path(sys.argv[1]).write_text(json.dumps(nb, indent=1))
