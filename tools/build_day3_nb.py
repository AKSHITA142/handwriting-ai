"""Builds notebooks/day3_fast_page_pdf.ipynb (run from the project root: python tools/build_day3_nb.py <out>)."""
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
# Day 3: fast generation + first handwritten PDF

1. **Check** the fast generator gives the same output as Eruku's own code (on the real model).
2. **Measure** speed: original vs fast vs batched (vs fp16).
3. **Write a full page** of notes in your handwriting and download it as a PDF.

**Why it is faster** (details in `ml/generate/eruku_fast.py`):
- Eruku's "CFG" runs the model twice per step, but both passes are identical with its settings → one pass.
- Eruku re-runs the whole model over the whole line at every step → encode the text once + cache.
- Eruku writes one line at a time → lines that share a reference are written together.

### Before you run
Same dataset as Day 2 (your full pages). **GPU T4**, **Internet On**, **Run All** (about 10–15 min).
""")

code(r"""
# Cell 1: install (same pinned versions)
!pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface_hub==0.34.3" "einops>=0.7.0" "accelerate>=0.30"
""")

code(r"""
# Cell 2: write the project's ml/ package and import it
import os, sys, glob, json, time, textwrap, zipfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message=".*past_key_values.*")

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
from PIL import Image, ImageOps

from ml.style.profile import build_profile
from ml.generate.eruku_fast import FastEruku, token_budget
from ml.generate.line_writer import cer, choose_page_references
from ml.layout.compose import compose_pages, save_pdf
from ml.pipeline import text_to_pdf

assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU, then restart."
DEVICE = "cuda"
OUT = Path("/kaggle/working/day3"); OUT.mkdir(parents=True, exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0), "| ml files:", len(SOURCES))


def show(items, title=None, width=14):
    fig, axes = plt.subplots(len(items), 1, figsize=(width, 1.3 * len(items) + 0.5), squeeze=False)
    for ax, (img, cap) in zip(axes.flat, items):
        ax.axis("off"); ax.imshow(img, cmap="gray")
        ax.set_title(textwrap.shorten(cap, 120), fontsize=9, loc="left")
    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    plt.tight_layout(); plt.show()


def show_page(img, title):
    plt.figure(figsize=(10, 14)); plt.imshow(img); plt.axis("off"); plt.title(title, loc="left"); plt.show()
""")

code(r"""
# Cell 3: TrOCR (quality check: reads every generated line back)
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

trocr_proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(DEVICE).eval()


@torch.inference_mode()
def read_line(img):
    pv = trocr_proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to(DEVICE)
    return trocr_proc.batch_decode(trocr.generate(pv, max_new_tokens=96), skip_special_tokens=True)[0].strip()

print("TrOCR ready")
""")

code(r"""
# Cell 4: style profile from your pages (same code as Day 2, ~10 s)
page_files = sorted(f for f in glob.glob("/kaggle/input/**/*", recursive=True)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
PAGES = [(Path(f).stem.replace(" ", "_"), ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in page_files]
profile, all_lines = build_profile("me", PAGES, OUT / "profile", read_fn=read_line)
print(f"{len(all_lines)} lines, {len(profile.reference_lines)} references | x-height {profile.x_height_px:.0f}px, "
      f"char width {profile.avg_char_width_px:.1f}px, spacing {profile.line_spacing_px:.0f}px, slant {profile.slant_deg:+.0f} deg")
""")

code(r"""
# Cell 5: load Eruku + fast generator
from transformers import AutoModel

eruku = AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True).to(DEVICE).eval()
fe = FastEruku(eruku, fp16=False)
REF = Image.open(profile.reference_lines[0].image_path)
print("ready | reference:", profile.reference_lines[0].id)
""")

md(r"""
## Test A: does the fast loop give the same result as Eruku's own code?
Same reference encoding goes into both. Expect **same size** and **pixel difference close to 0**.
""")

code(r"""
# Cell 6
chk = fe.check_against_original(REF, "Plants make their own food using sunlight")
print({k: v for k, v in chk.items() if not k.endswith("_img")})
show([(chk["orig_img"], f"Eruku original loop: {chk['original_s']}s"),
      (chk["fast_img"], f"fast loop: {chk['fast_s']}s")], "Test A")
""")

md(r"""
## Test B: speed
Seconds **per line** for 8 lines: Eruku's original way (Day 2 setting) vs fast (one at a time) vs fast batched vs fast batched + fp16.
""")

code(r"""
# Cell 7
LINES8 = ["Plants make their own food using sunlight", "This process is called photosynthesis",
          "and it takes place inside the green leaves", "Water and carbon dioxide are needed",
          "Oxygen is released into the air as a result", "Chlorophyll gives leaves their green colour",
          "Energy from the sun is stored as glucose", "Animals depend on plants for their food"]
rows = []

def record(mode, imgs, secs):
    for t, im in zip(LINES8, imgs):
        rows.append({"mode": mode, "text": t, "cer": cer(read_line(im), t), "sec_per_line": secs / len(imgs)})

style = fe.style_latents(REF)
# 1) original: eruku.generate, cfg 1.25 (what Days 1-2 used), first 3 lines only (slow)
t0 = time.time(); imgs = []
for t in LINES8[:3]:
    out, _ = eruku.generate(decoder_inputs_embeds_vae=torch.cat([style, torch.ones(1, 1, 8, device=DEVICE)], 1),
                            style_text=[""], gen_text=[t], cfg_scale=1.25, max_new_tokens=token_budget(t))
    imgs.append(fe._to_pil(out))
secs = time.time() - t0
for t, im in zip(LINES8[:3], imgs):
    rows.append({"mode": "1 original (cfg 1.25)", "text": t, "cer": cer(read_line(im), t), "sec_per_line": secs / 3})
# 2) fast, one line at a time
t0 = time.time(); imgs = [fe.generate(style, [t])[0].image for t in LINES8]; record("2 fast, one by one", imgs, time.time() - t0)
# 3) fast, all 8 in one batch
t0 = time.time(); outs = fe.generate(style, LINES8); record("3 fast, batch of 8", [o.image for o in outs], time.time() - t0)
batch_imgs = [o.image for o in outs]
# 4) fast, batch + fp16
fe.fp16 = True
try:
    t0 = time.time(); outs16 = fe.generate(style, LINES8); record("4 fast, batch 8 + fp16", [o.image for o in outs16], time.time() - t0)
    fp16_imgs = [o.image for o in outs16]
except Exception as e:
    print("fp16 failed:", e); fp16_imgs = None
fe.fp16 = False

speed = pd.DataFrame(rows).groupby("mode")[["sec_per_line", "cer"]].mean().round(3)
display(speed)
base = speed.loc["1 original (cfg 1.25)", "sec_per_line"]
for m in speed.index:
    print(f"{m:28s} {base / speed.loc[m, 'sec_per_line']:5.1f}x faster than original")
show([(im, f"batch | {t}") for im, t in zip(batch_imgs[:4], LINES8)] +
     ([(im, f"fp16 | {t}") for im, t in zip(fp16_imgs[:4], LINES8)] if fp16_imgs else []), "Batched output (and fp16)")
""")

code(r"""
# Cell 8: keep fp16 only if it is faster AND reads as well as fp32
if "4 fast, batch 8 + fp16" in speed.index:
    s32, s16 = speed.loc["3 fast, batch of 8"], speed.loc["4 fast, batch 8 + fp16"]
    fe.fp16 = bool(s16["cer"] <= s32["cer"] + 0.03 and s16["sec_per_line"] < 0.85 * s32["sec_per_line"])
print("Using fp16:", fe.fp16)
""")

md(r"""
## Full page → PDF
Word wrap uses **your** character width, 3 references rotate line by line, every line is read back
by TrOCR and retried with another reference if it reads badly.
""")

code(r"""
# Cell 9: one page of notes in your handwriting
NOTES = '''# Photosynthesis

Plants make their own food using sunlight. This process is called photosynthesis and it takes place inside the green leaves, mostly in small parts of the cell called chloroplasts.

The plant takes in carbon dioxide from the air through tiny pores in its leaves and water from the soil through its roots. Chlorophyll, the green pigment, traps the energy of sunlight. Using this energy the plant turns water and carbon dioxide into glucose and releases oxygen into the air.

Glucose is used by the plant for energy and growth, and some of it is stored as starch. Almost all life on Earth depends on photosynthesis, because it produces the oxygen we breathe and the food that animals eat.

Important points: light, water and carbon dioxide are needed; oxygen and glucose are produced.'''

res = text_to_pdf(NOTES, profile, fe, str(OUT / "notes_ruled.pdf"), template="ruled",
                  read_fn=read_line, k_refs=3, max_batch=16)
print({k: v for k, v in res.items() if k not in ("page_images", "planned", "generated")})
for i, pg in enumerate(res["page_images"]):
    show_page(pg, f"Page {i + 1} (ruled)")
""")

code(r"""
# Cell 10: same lines on a plain page (no re-generation), plus per-line report
plain = compose_pages(res["planned"], [g.image if g else None for g in res["generated"]], profile, "plain", seed=11)
save_pdf(plain, str(OUT / "notes_plain.pdf"))
show_page(plain[0], "Page 1 (plain)")
rep = pd.DataFrame([{"line": g.text, "ref": g.reference_id, "cer": g.cer, "attempts": g.attempts}
                    for g in res["generated"] if g])
display(rep)
""")

code(r"""
# Cell 11: download (Output tab -> day3_results.zip: both PDFs + speed table)
speed.to_csv(OUT / "speed.csv"); rep.to_csv(OUT / "lines.csv", index=False)
zip_path = Path("/kaggle/working/day3_results.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        if f.suffix in (".pdf", ".csv", ".json"):
            z.write(f, f.relative_to(OUT.parent))
print("Saved", zip_path, "| peak VRAM", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB")
""")

md(r"""
## Day 3 checklist

| Check | Pass when |
|---|---|
| Test A | same size, pixel difference about 0 |
| Test B | batched is several times faster per line; CER not worse |
| Page | looks like your notebook; every line readable; no line runs past the edge |
| Speed | seconds per line in cell 9 (target: one page in under 2 minutes) |

Send screenshots of cells 6, 7, 9, 10, and the downloaded PDF if you can.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
Path(sys.argv[1]).write_text(json.dumps(nb, indent=1))
print("wrote", sys.argv[1], len(cells), "cells,", len(SOURCES), "ml files embedded")
