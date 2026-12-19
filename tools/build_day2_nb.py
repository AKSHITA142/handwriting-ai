"""Builds notebooks/day2_style_profile.ipynb (run from the project root: python build_nb2.py <out>)."""
import json
import sys
from pathlib import Path

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip("\n")})


ML_FILES = ["ml/__init__.py", "ml/core/__init__.py", "ml/core/types.py", "ml/core/interfaces.py",
            "ml/style/__init__.py", "ml/style/lines.py", "ml/style/reference_check.py",
            "ml/style/metrics.py", "ml/style/profile.py"]
SOURCES = {p: Path(p).read_text() for p in ML_FILES}

md(r"""
# Day 2: style profile from full notebook pages

**Goal:** turn a user's uploaded pages into a **style profile**, with no typing from the user.

```
pages -> extract_lines -> check_reference (good / weak / skip) -> TrOCR tag (internal only)
      -> metrics (x-height, slant, spacing, margin) -> 20 reference lines -> profile.json
```

Then an end-to-end check: write a short paragraph where **the code picks the reference for every line**.

### Before you run
1. **Upload 3–5 full notebook pages** (normal phone photos, whole page, ruled paper is fine).
   *Add Input → your dataset → New Version*, or make a new dataset. Old line crops can stay.
2. **Optional but recommended:** one extra page where you copy this text by hand
   (it covers every capital, digit and symbol; Day 1 showed Eruku cannot copy characters it never saw):
   ```
   The quick brown fox jumps over the lazy dog.
   Pack my box with five dozen liquor jugs!
   THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG
   0 1 2 3 4 5 6 7 8 9 = 25% + 9.8 m/s
   Is it (really) 10:45? "Yes"; e-mail: me@notes_v2 'ok'
   ```
3. **Settings → Accelerator → GPU T4**, **Internet → On**, then **Run All** (about 10 minutes).
""")

code(r"""
# Cell 1: install (same pinned versions as Day 1)
!pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface_hub==0.34.3" "einops>=0.7.0" "accelerate>=0.30"
""")

code(r"""
# Cell 2: write the project's ml/ package (same files as in the repo) and import it
import os, sys, glob, json, time, textwrap, zipfile
from pathlib import Path

SOURCES = """ + repr(SOURCES) + r"""
ROOT = Path("/kaggle/working/project")
for rel, src in SOURCES.items():
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw
import torchvision.transforms as T

from ml.style.lines import extract_lines
from ml.style.metrics import to_height64
from ml.style.profile import build_profile, select_reference, load_profile, COVERAGE_TEXT

assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU, then restart."
DEVICE = "cuda"
OUT = Path("/kaggle/working/day2")
OUT.mkdir(parents=True, exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0), "| ml package ready:", len(SOURCES), "files")


def show(items, title=None, width=14):
    # items: list of (PIL image, caption)
    fig, axes = plt.subplots(len(items), 1, figsize=(width, 1.3 * len(items) + 0.5), squeeze=False)
    for ax, (img, cap) in zip(axes.flat, items):
        ax.axis("off"); ax.imshow(img, cmap="gray")
        ax.set_title(textwrap.shorten(cap, 120), fontsize=9, loc="left")
    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    plt.tight_layout(); plt.show()
""")

code(r"""
# Cell 3: TrOCR, used only to tag which letters a line contains (and to score generated lines)
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

trocr_proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(DEVICE).eval()


@torch.inference_mode()
def read_line(img):
    pv = trocr_proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to(DEVICE)
    return trocr_proc.batch_decode(trocr.generate(pv, max_new_tokens=96), skip_special_tokens=True)[0].strip()


def cer(pred, target):
    a, b = " ".join(pred.split()), " ".join(target.split())
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return round(prev[-1] / max(1, len(b)), 3)

print("TrOCR ready")
""")

md(r"""
## Step 1: line detection on your pages
Green box = line found. Check that **every handwritten line has one box** and no box covers
a ruled line, margin or page edge.
""")

code(r"""
# Cell 4: find pages, draw detected lines on each one
page_files = sorted(f for f in glob.glob("/kaggle/input/**/*", recursive=True)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
PAGES = [(Path(f).stem.replace(" ", "_"), ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in page_files]
print(len(PAGES), "image(s):", [n for n, _ in PAGES])

for name, photo in PAGES:
    dbg = {}
    t0 = time.time()
    lines = extract_lines(photo, debug=dbg)
    view = Image.fromarray(dbg["norm"]).convert("RGB")
    d = ImageDraw.Draw(view)
    for k, b in enumerate(dbg["boxes"]):
        d.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]], outline=(0, 170, 0), width=3)
        d.text((b["x0"] + 4, b["y0"] + 2), f"L{k:02d}", fill=(200, 0, 0))
    plt.figure(figsize=(9, 9 * view.height / view.width))
    plt.imshow(view); plt.axis("off")
    plt.title(f"{name}: {len(lines)} lines in {time.time() - t0:.2f}s", loc="left"); plt.show()
""")

md(r"""
## Step 2: build the profile
Every line is tidied and judged: **good** (used as reference), **weak** (short, used only if needed),
**skip** (ruled line / underline left: never used). All lines are kept for the future model.
""")

code(r"""
# Cell 5: build the style profile
t0 = time.time()
profile, all_lines = build_profile("me", PAGES, OUT / "profile", read_fn=read_line)
print(f"Profile built in {time.time() - t0:.1f}s from {len(PAGES)} image(s), {len(all_lines)} lines")

df = pd.DataFrame([{"line": l.id, "verdict": l.verdict, "quality": l.quality_score, "width64": l.width64,
                    "reference": l.is_reference, "TrOCR tag": l.transcription} for l in all_lines])
display(df)
print(df["verdict"].value_counts().to_string())

skipped = [l for l in all_lines if l.verdict == "skip"]
if skipped:
    show([(Image.open(l.image_path), f"SKIP {l.id}") for l in skipped], "Skipped lines (check they really are bad)")
""")

code(r"""
# Cell 6: what the profile learned
p = load_profile(OUT / "profile" / "profile.json")
print(f"x-height      : {p.x_height_px:.1f} px  (at 64-px line height)")
print(f"slant         : {p.slant_deg:+.0f} deg  (+ = leans right)")
print(f"word gap      : {p.word_gap_px:.1f} px")
print(f"char width    : {p.avg_char_width_px:.1f} px")
print(f"line spacing  : {p.line_spacing_px:.1f} px")
print(f"left margin   : {p.margin_left_frac * 100:.1f}% of page width")
print(f"references    : {len(p.reference_lines)}  |  all lines kept: {len(p.all_line_ids)}")
print(f"missing chars : {p.missing_chars or 'none'}")
if p.missing_chars:
    print("\nTo fill the gaps, ask the user to copy this onto one page:\n" + COVERAGE_TEXT)

show([(to_height64(Image.open(l.image_path)), f"{l.id} | q={l.quality_score} | {l.transcription}")
      for l in p.reference_lines[:12]], "Reference lines (best 12)")
""")

md(r"""
## Step 3: end-to-end check
The code picks the reference for each line (most shared letters, never the same one twice in a row).
No transcription is passed to Eruku (Day 1, experiment 4).
""")

code(r"""
# Cell 7: Eruku + generation helper (settings decided on Day 1)
from transformers import AutoModel

eruku = AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True).to(DEVICE).eval()
CFG, MAX_REF_WIDTH = 1.25, 2048


def token_budget(text):
    return min(512, 8 * len(text) + 32)


def join_references(images, gap=40):
    imgs = [to_height64(i) for i in images]
    canvas = Image.new("RGB", (sum(i.width for i in imgs) + gap * (len(imgs) - 1), 64), "white")
    x = 0
    for i in imgs:
        canvas.paste(i, (x, 0)); x += i.width + gap
    return canvas


@torch.inference_mode()
def gen_line(style_img, text):
    style = to_height64(style_img)
    if style.width > MAX_REF_WIDTH:
        style = style.crop((0, 0, MAX_REF_WIDTH, 64))
    tensor = T.ToTensor()(style).to(DEVICE)
    inputs = eruku.get_model_inputs(style_img=[tensor], style_len=tensor.shape[-1], max_img_len=1024 * 1024)
    torch.cuda.synchronize(); t0 = time.time()
    out, special = eruku.generate(decoder_inputs_embeds_vae=inputs["decoder_inputs_embeds"],
                                  style_text=[""], gen_text=[text], cfg_scale=CFG,
                                  max_new_tokens=token_budget(text))
    torch.cuda.synchronize(); secs = round(time.time() - t0, 1)
    out = eruku._trim_white(out)
    arr = ((torch.clamp(out, -1, 1) + 1) * 127.5).byte().squeeze().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] != 3 else np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr), secs, bool(special[-1].item() == 1)

print("Eruku ready")
""")

code(r"""
# Cell 8: a short paragraph, reference chosen automatically per line
PARAGRAPH = [
    "Plants make their own food using sunlight",
    "This process is called photosynthesis and",
    "it takes place inside the green leaves",
    "Chapter 3: Cell Division (Part 2) is next",
]
RESULTS, items, prev = [], [], ()
for text in PARAGRAPH:
    ref = select_reference(p, text, avoid_ids=prev)
    img, secs, stopped = gen_line(Image.open(ref.image_path), text)
    read = read_line(img)
    RESULTS.append({"test": "paragraph", "ref": ref.id, "text": text, "trocr": read,
                    "cer": cer(read, text), "seconds": secs, "stopped_ok": stopped})
    items.append((img, f"ref {ref.id} | CER {cer(read, text)} | {secs}s | \"{read}\""))
    prev = (ref.id,)
show(items, "Paragraph with automatic reference choice")
""")

code(r"""
# Cell 9: re-test from Day 1 with clean references: 1 reference vs 2 joined
items = []
for text in PARAGRAPH[:3]:
    r1 = select_reference(p, text)
    r2 = select_reference(p, text, avoid_ids=(r1.id,))
    for tag, style in (("1ref", Image.open(r1.image_path)),
                       ("2refs", join_references([Image.open(r1.image_path), Image.open(r2.image_path)]))):
        img, secs, stopped = gen_line(style, text)
        read = read_line(img)
        RESULTS.append({"test": tag, "ref": r1.id, "text": text, "trocr": read,
                        "cer": cer(read, text), "seconds": secs, "stopped_ok": stopped})
        items.append((img, f"{tag} | CER {cer(read, text)} | {secs}s"))
show(items, "1 reference vs 2 joined")
""")

code(r"""
# Cell 10: summary + download (Output tab -> day2_results.zip)
res = pd.DataFrame(RESULTS)
res.to_csv(OUT / "results.csv", index=False)
display(res.groupby("test")[["cer", "seconds"]].agg(["mean", "max"]).round(3))
print(f"Stopped on its own: {res['stopped_ok'].mean() * 100:.0f}% | peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

zip_path = Path("/kaggle/working/day2_results.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        z.write(f, f.relative_to(OUT.parent))
print("Saved", zip_path)
""")

md(r"""
## Day 2 checklist

| Check | Pass when |
|---|---|
| Cell 4: line boxes | every written line has exactly one box; no ruling / margin / edge boxed |
| Cell 5: verdicts | real full lines are **good**; only genuinely messy lines are **skip** |
| Cell 6: metrics | slant and spacing look right for your writing; missing chars are listed |
| Cell 8: paragraph | every line readable (CER < 0.15), no runaway lines, style consistent line to line |
| Cell 9: 1 vs 2 refs | decides whether Day 3 joins 2 references |

Send screenshots of cells 4, 5, 6, 8, 9 and 10.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
Path(sys.argv[1]).write_text(json.dumps(nb, indent=1))
print("wrote", sys.argv[1], len(cells), "cells")
