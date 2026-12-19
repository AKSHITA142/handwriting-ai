"""Builds notebooks/day1_eruku_test.ipynb (run: python build_nb.py <output_path>)."""
import json
import sys

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip("\n")})


md(r"""
# Day 1: Eruku feasibility test

**Goal:** prove that Eruku can write new text in *your* handwriting before building anything else.

| # | Experiment | Question it answers |
|---|---|---|
| 1 | Smoke test (demo style) | Does the model load and generate at all? |
| 2 | Your handwriting | Does the output look like you? |
| 3 | 1 vs 2 vs 3 joined references | Does showing more of your writing help? |
| 4 | With vs without transcription | Does giving the reference's text help? |
| 5 | CFG scale sweep | Which `cfg_scale` balances style and accuracy? |
| 6 | Digits, punctuation, capitals | Which characters are weak? |
| 7 | Timing | Seconds per line and per page on this GPU |

Every generated line is read back by **TrOCR** and scored with **CER** (character error rate, lower is better).

### Before you run
1. **Settings → Accelerator → GPU T4 x2** (or P100).
2. **Settings → Internet → On** (needed to download models).
3. **Add your handwriting** (optional for the first run, needed for experiments 2–6):
   *Add Input → Upload → New Dataset*, upload photos, name it e.g. `my-handwriting`.
   - **Best:** 5–20 crops of single lines (wide images, one line each).
   - **Also works:** full notebook page photos; cell 5 splits them into lines roughly.
4. **Run All.** First run takes ~5 min to download models (~4 GB).
""")

code(r"""
# Cell 1: install pinned versions that match Eruku's custom code
!pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface_hub==0.34.3" "einops>=0.7.0" "accelerate>=0.30"
""")

code(r"""
# Cell 2: imports, GPU check, settings
import os, glob, json, time, random, textwrap, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

assert torch.cuda.is_available(), "No GPU! Settings -> Accelerator -> GPU, then restart."
DEVICE = "cuda"
print("GPU:", torch.cuda.get_device_name(0))
print("torch", torch.__version__)

OUT = Path("/kaggle/working/day1")
(OUT / "images").mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# Sentences used across experiments (roughly one notebook line each)
TEST_SENTENCES = [
    "Photosynthesis happens in the leaves of plants",
    "The mitochondria is the powerhouse of the cell",
    "Water boils at one hundred degrees celsius",
]
RESULTS = []   # every generation is logged here -> results.csv
""")

code(r"""
# Cell 3: load Eruku
from transformers import AutoModel

t0 = time.time()
eruku = AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True)
eruku.to(DEVICE).eval()
print(f"Eruku loaded in {time.time() - t0:.1f}s | "
      f"VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
""")

code(r"""
# Cell 4: TrOCR (reads generated lines back) + CER metric
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

trocr_proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(DEVICE).eval()


@torch.inference_mode()
def read_line(img: Image.Image) -> str:
    pixel_values = trocr_proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to(DEVICE)
    ids = trocr.generate(pixel_values, max_new_tokens=96)
    return trocr_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, target: str) -> float:
    pred, target = " ".join(pred.split()), " ".join(target.split())
    return levenshtein(pred, target) / max(1, len(target))


print("TrOCR ready. Sanity:", round(cer("helo world", "hello world"), 3))
""")

md(r"""
### Style samples
Cell 5 loads two kinds of style references:
- **Demo styles** from the official Eruku demo (so experiment 1 works with no upload).
- **Your handwriting** from any dataset under `/kaggle/input`. Every photo (single line, strip or full page)
  goes through `extract_lines()`: deskew, remove ruled lines, margin lines and page-curl marks,
  then split into separate clean lines (Day 2 adds docTR on top of this).

TrOCR then reads each line. **Check the printed list** and correct any misread line in
`MANUAL_TRANSCRIPTIONS` (key = the printed line name), then re-run this cell.
""")

LINECUT_SRC = open("/tmp/d1test/linecut.py").read()

code(r"""
# Cell 5: load and clean style references
from huggingface_hub import hf_hub_download

# Fix TrOCR mistakes here. Key = line name printed below, value = exact text in that line.
MANUAL_TRANSCRIPTIONS = {
    "photo1_L00": "Hello I am Akshita. This is my",
    "photo1_L01": "handwriting.",
    "photo2_L00": "Thing is very careful for the image",
    "photo2_L01": "generation",
    "photo3_L00": "My school name is M.I. Jariwala.",
    "photo4_L00": "I have completed my graduation from the",
    "photo4_L01": "Adani University.",
    "phopto5_L00": "This is too complex compitition.",
}

""" + LINECUT_SRC + r"""

def _col_extent(ink):
    # vertical ink extent per column (-1 = empty column)
    any_ = ink.any(0)
    top = np.argmax(ink, 0)
    bot = ink.shape[0] - 1 - np.argmax(ink[::-1], 0)
    return np.where(any_, bot - top, -1)


def check_reference(line, text):
    # Tidy a reference line and judge whether Eruku can safely use it:
    # - cuts ruled-line tails / dashes stuck to either end (even when joined to a 'y' descender)
    # - squeezes very wide blank gaps (Eruku copies them, then writes nothing)
    # - skips lines that still contain a long flat stroke (underline / ruling) -> runaway generations
    # - marks very short lines as weak (too few letters to learn the style from)
    g = np.array(line.convert("L"))
    h = g.shape[0]
    ink = g < 200                                  # catches faint, grey ruling too
    ext = _col_extent(ink)
    thick = np.flatnonzero(ext > 0.12 * h)         # columns that contain real letter strokes
    if len(thick):
        x0, x1 = thick[0], thick[-1] + 1
        # anything beyond the outermost letter column is only thin strokes: keep short ones
        # (full stop, comma), cut long ones (ruled line, dash, margin stub)
        if (ext[x1:] >= 0).sum() > 0.6 * h:
            g = g[:, :x1 + 6]; ink = ink[:, :x1 + 6]
        if (ext[:x0] >= 0).sum() > 0.6 * h:
            g = g[:, max(0, x0 - 6):]; ink = ink[:, max(0, x0 - 6):]
    # drop tiny specks alone at either end
    cols = ink.any(0)
    xs = np.flatnonzero(cols)
    if len(xs):
        pieces = np.split(xs, np.flatnonzero(np.diff(xs) > 0.3 * h) + 1)
        def flat(p):
            ys = np.flatnonzero(ink[:, p[0]:p[-1] + 1].any(1))
            return ys[-1] - ys[0] <= 0.2 * h
        while len(pieces) > 1 and flat(pieces[-1]):
            pieces.pop()
        while len(pieces) > 1 and flat(pieces[0]):
            pieces.pop(0)
        a0, a1 = max(0, pieces[0][0] - 8), pieces[-1][-1] + 9
        g = g[:, a0:a1]; ink = ink[:, a0:a1]; cols = ink.any(0)
    # squeeze blank gaps wider than 0.6 x line height
    keep, run = [], 0
    for x, c in enumerate(cols):
        run = 0 if c else run + 1
        if c or run <= int(0.6 * h):
            keep.append(x)
    g = g[:, keep]; ink = ink[:, keep]
    line = Image.fromarray(g).convert("RGB")
    # longest run of thin-only columns left inside the line (small gaps tolerated)
    ext = _col_extent(ink)
    longest = run = gap = 0
    for e in ext:
        if 0 <= e <= 0.12 * h:
            run, gap = run + 1 + gap, 0
        elif e < 0 and run and gap < 6:
            gap += 1
        else:
            run, gap = 0, 0
        longest = max(longest, run)
    width64 = int(g.shape[1] * 64 / h)
    letters = sum(ch.isalnum() for ch in text)
    why = []
    if longest > 1.5 * h:
        why.append("long flat stroke (ruled line / underline)")
    if letters < 8 or width64 < 300:
        why.append("too short")
    verdict = "skip" if any("flat" in w for w in why) else ("weak" if why else "good")
    return line, {"verdict": verdict, "why": ", ".join(why), "width64": width64}

STYLES = []   # dicts: {name, image, text, source}

# Demo styles from the official Eruku Space
demo_text = {"style_1.png": 'assuredness "Bella Bella Marie" (Parlophone), a lively song that changes tempo mid-way.'}
for fname in ["style_1.png", "style_2.png", "style_3.png"]:
    try:
        p = hf_hub_download("carminezacc/eruku", f"examples/{fname}", repo_type="space")
        img = Image.open(p).convert("RGB")
        STYLES.append({"name": f"demo_{fname[:-4]}", "image": img,
                       "text": demo_text.get(fname) or read_line(img), "source": "demo"})
    except Exception as e:
        print("Could not fetch demo style", fname, "->", e)

# Your handwriting: every photo goes through extract_lines()
user_files = sorted(f for f in glob.glob("/kaggle/input/**/*", recursive=True)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
for f in user_files:
    lines = extract_lines(Image.open(f))
    stem = Path(f).stem
    print(f"{Path(f).name}: {len(lines)} line(s)")
    for k, line in enumerate(lines):
        name = f"{stem}_L{k:02d}"
        auto = read_line(line)
        text = MANUAL_TRANSCRIPTIONS.get(name, auto)
        flag = "  (manual)" if name in MANUAL_TRANSCRIPTIONS else ""
        line, q = check_reference(line, text)
        print(f'   {name}: "{text}"{flag}   [{q["verdict"]}{": " + q["why"] if q["why"] else ""}]')
        STYLES.append({"name": f"user_{name}", "image": line, "text": text, "source": "user", "q": q})

# Best references first; "skip" lines are never used (they cause runaway / garbage generations)
USER_STYLES = sorted([s for s in STYLES if s["source"] == "user" and s["q"]["verdict"] != "skip"],
                     key=lambda s: (s["q"]["verdict"] != "good", -s["q"]["width64"]))
print("Skipped as references:", [s["name"] for s in STYLES if s.get("q", {}).get("verdict") == "skip"])
print(f"\n{len(STYLES)} style lines loaded ({len(USER_STYLES)} yours).")
if not USER_STYLES:
    print("No uploaded handwriting found -> experiments 2-6 will use the demo styles instead.")


def show(items, title=None, cols=1, width=14):
    # items: list of (PIL image, caption)
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width, 1.3 * rows + 0.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, cap) in zip(axes.flat, items):
        ax.imshow(img, cmap="gray")
        ax.set_title(textwrap.shorten(cap, 110), fontsize=9, loc="left")
    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    plt.tight_layout()
    plt.show()


show([(s["image"], f'{s["name"]}  |  "{s["text"]}"') for s in STYLES[:12]], "Style references (first 12)")
""")

md(r"""
### Generation wrapper
Same preprocessing as Eruku's official `generate_handwriting()`, but it also reports whether the model
stopped on its own (end-of-generation token) and how many strips it produced.
""")

code(r"""
# Cell 6: generation wrapper + logging
import torchvision.transforms as T


def to_height64(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    new_w = max(64, int(64 * img.width / img.height))
    return img.resize((new_w, 64), Image.LANCZOS)


def join_references(images, gap: int = 40) -> Image.Image:
    # Put several reference lines side by side (all at height 64) with white gaps.
    imgs = [to_height64(i) for i in images]
    total = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (total, 64), "white")
    x = 0
    for i in imgs:
        canvas.paste(i, (x, 0))
        x += i.width + gap
    return canvas


MAX_REF_WIDTH = 2048        # px at height 64 (~256 strips); longer references get very slow


def token_budget(text: str) -> int:
    # One strip = 8 px at height 64; handwriting needs roughly 3-5 strips per character.
    # Capping stops a runaway generation if Eruku never emits its end signal.
    return min(512, 8 * len(text) + 32)


@torch.inference_mode()
def gen_line(style_img, style_text, text, cfg=1.25, max_new_tokens=None):
    max_new_tokens = max_new_tokens or token_budget(text)
    style = to_height64(style_img)
    if style.width > MAX_REF_WIDTH:                    # too long: keep the start, drop the text
        style = style.crop((0, 0, MAX_REF_WIDTH, 64))   # (it would no longer match the image)
        style_text = ""
    tensor = T.ToTensor()(style).to(DEVICE)
    inputs = eruku.get_model_inputs(style_img=[tensor], style_len=tensor.shape[-1], max_img_len=1024 * 1024)
    torch.cuda.synchronize(); t0 = time.time()
    out, special = eruku.generate(decoder_inputs_embeds_vae=inputs["decoder_inputs_embeds"],
                                  style_text=[style_text], gen_text=[text],
                                  cfg_scale=cfg, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize(); secs = time.time() - t0
    out = eruku._trim_white(out)
    arr = ((torch.clamp(out, -1, 1) + 1) * 127.5).byte().squeeze().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] != 3 else np.transpose(arr, (1, 2, 0))
    img = Image.fromarray(arr)
    stopped = bool(special[-1].item() == 1)               # 1 = EOG token reached
    n_new = int((special == 2).sum().item())               # generated image strips
    return img, secs, stopped, n_new


def run(exp, style_name, style_img, style_text, text, cfg=1.25, tag=""):
    img, secs, stopped, n_new = gen_line(style_img, style_text, text, cfg)
    pred = read_line(img)
    row = {"exp": exp, "style": style_name, "tag": tag, "cfg": cfg, "target": text, "trocr": pred,
           "cer": round(cer(pred, text), 3), "seconds": round(secs, 2), "stopped_ok": stopped,
           "strips": n_new, "out_width": img.width}
    fname = f'{exp}_{style_name}_{tag}_{len(RESULTS):03d}.png'.replace(" ", "_")
    img.save(OUT / "images" / fname)
    row["file"] = fname
    RESULTS.append(row)
    return img, row
""")

md("## Experiment 1: smoke test")

code(r"""
# Cell 7: one line with the first demo style
s = STYLES[0]
img, row = run("e1_smoke", s["name"], s["image"], s["text"], "The quick brown fox jumps over the lazy dog")
print(row)
show([(to_height64(s["image"]), "REFERENCE: " + s["text"]),
      (img, f'GENERATED  | TrOCR: "{row["trocr"]}"  | CER {row["cer"]}  | {row["seconds"]}s')])
""")

md(r"""
## Experiment 2: does it look like the writer?
Each reference writes 3 new sentences. **Judge by eye**: would a friend recognise the handwriting?
""")

code(r"""
# Cell 8
pool = USER_STYLES if USER_STYLES else STYLES
chosen = pool[:4]
for s in chosen:
    items = [(to_height64(s["image"]), "REFERENCE: " + s["text"])]
    for sent in TEST_SENTENCES:
        img, row = run("e2_likeness", s["name"], s["image"], s["text"], sent)
        items.append((img, f'CER {row["cer"]} | {row["seconds"]}s | "{row["trocr"]}"'))
    show(items, s["name"])
""")

md(r"""
## Experiment 3: 1 vs 2 vs 3 joined references
Joins several of the writer's lines side by side so Eruku sees more letters in one call.
""")

code(r"""
# Cell 9
pool = USER_STYLES if len(USER_STYLES) >= 3 else STYLES
if len(pool) < 3:
    print("Need at least 3 style lines for this experiment.")
else:
    refs = pool[:3]
    sent = TEST_SENTENCES[0]
    items = []
    for k in (1, 2, 3):
        joined = join_references([r["image"] for r in refs[:k]])
        jtext = " ".join(r["text"] for r in refs[:k])
        img, row = run("e3_joined", refs[0]["name"], joined, jtext, sent, tag=f"{k}refs")
        items += [(joined, f"{k} reference(s) joined"),
                  (img, f'-> CER {row["cer"]} | {row["seconds"]}s | "{row["trocr"]}"')]
    show(items, "Joined references")
""")

md("## Experiment 4: with vs without the reference transcription")

code(r"""
# Cell 10
pool = USER_STYLES if USER_STYLES else STYLES
items = []
for s in pool[:3]:
    for use_text in (True, False):
        img, row = run("e4_styletext", s["name"], s["image"], s["text"] if use_text else "",
                       TEST_SENTENCES[1], tag="with_text" if use_text else "no_text")
        items.append((img, f'{s["name"]} | {"WITH" if use_text else "WITHOUT"} transcription | CER {row["cer"]}'))
show(items, "Does the transcription help?")
""")

md("## Experiment 5: CFG scale sweep")

code(r"""
# Cell 11
pool = USER_STYLES if USER_STYLES else STYLES
s = pool[0]
items = []
for cfg in (1.0, 1.25, 1.5, 2.0):
    img, row = run("e5_cfg", s["name"], s["image"], s["text"], TEST_SENTENCES[2], cfg=cfg, tag=f"cfg{cfg}")
    items.append((img, f'cfg {cfg} | CER {row["cer"]} | {row["seconds"]}s | "{row["trocr"]}"'))
show(items, f'CFG sweep ({s["name"]})')
""")

md("## Experiment 6: digits, punctuation, capitals")

code(r"""
# Cell 12
HARD = [
    "Chapter 3: Cell Division (Part 2)",
    "Area = 25 cm, speed 9.8 m/s, 100% done!",
    "NASA, UNESCO and WHO met in 2024; why?",
    "e-mail: notes_v2 @ 10:45 am - see p. 17",
]
pool = USER_STYLES if USER_STYLES else STYLES
s = pool[0]
items = []
for sent in HARD:
    img, row = run("e6_chars", s["name"], s["image"], s["text"], sent)
    items.append((img, f'CER {row["cer"]} | target: "{sent}" | TrOCR: "{row["trocr"]}"'))
show(items, "Hard characters")
""")

md("## Experiment 7: timing and summary")

code(r"""
# Cell 13
df = pd.DataFrame(RESULTS)
df.to_csv(OUT / "results.csv", index=False)

lines_per_page = 28
mean_s = df["seconds"].mean()
print(f"Generations: {len(df)}")
print(f"Mean seconds per line : {mean_s:.2f}  (median {df['seconds'].median():.2f})")
print(f"Estimated per page    : {mean_s * lines_per_page:.0f}s for {lines_per_page} lines (sequential, 1 GPU)")
print(f"Stopped on its own    : {df['stopped_ok'].mean() * 100:.0f}% of lines")
print(f"Peak VRAM             : {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
print("\nMean CER by experiment / setting:")
display(df.groupby(["exp", "tag"])["cer"].agg(["mean", "count"]).round(3))
""")

code(r"""
# Cell 14: zip everything for download (Output tab -> day1_results.zip)
zip_path = Path("/kaggle/working/day1_results.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        z.write(p, p.relative_to(OUT.parent))
print("Saved", zip_path, f"({zip_path.stat().st_size / 1e6:.1f} MB)")
""")

md(r"""
## Day 1 decisions (from the 18 Dec 2026 run)

| Question | Answer | Evidence |
|---|---|---|
| Looks like the writer? | **Yes, 4/5** | Exp 2 with clean references: 9 of 9 lines CER 0.00 to 0.09 |
| Joined references | **1 for now (max 2)** | 3 joined is over 2048 px, gets cropped, then fails. Re-test 2 with clean lines |
| Reference transcription needed? | **No** | Exp 4: without text CER 0.000 vs with text 0.022 |
| `cfg_scale` | **1.25** | 1.0 failed; 1.5 and 2.0 are worse and add a junk glyph at the start |
| Weak characters | `: ( ) @ _` and capitals that are missing from the references | Exp 6 CER 0.43. Digits, `= . , % ! /` are OK |
| Speed | **about 24 s per line (median); about 11 min per 28-line page** | T4; Day 3 must speed this up |
| Runaway lines | 17% of lines (all caused by a reference with a ruled line) | Fixed by `check_reference` + `token_budget` |
| VRAM | 10.2 GB peak | Fits T4 (16 GB), L4/A10G (24 GB) |
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")

with open(sys.argv[1], "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", sys.argv[1], len(cells), "cells")
