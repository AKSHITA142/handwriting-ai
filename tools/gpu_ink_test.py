"""One-off GPU experiment: can Eruku itself write with fewer broken strokes?

Runs as its OWN Modal app ("handwriting-inktest"), so the live site is not touched. It reads the
user's current style profile from the handwriting-data Volume and compares, for the same sentences
and the same 3 reference lines:

  A  current   : style read with random noise (vae ... latent_dist.sample()), 1 try
  B  no noise  : style read without noise (latent_dist.mode()), 1 try
  C  best of 3 : with noise, 3 tries, keep the least broken (what a break-aware retry would do)

Every line goes through restore_ink (as in the real pipeline), then is measured:
  breaks = separate ink pieces per letter (lower = more continuous; the writer's own lines = baseline)
  cer    = TrOCR read-back error (lower = more correct letters)

Run from the project root (about 3-4 minutes on one T4, roughly $0.03-0.05):

    modal run tools/gpu_ink_test.py --uid <user id>

Results land in debug_out/gpu_test/ : summary.txt + one picture per sentence (A, B, C stacked).

Second mode, Eruku's own output vs ours (same lines, nothing else changed):

    modal run tools/gpu_ink_test.py::compare --uid <user id>

  -> debug_out/raw_vs_ours/raw/    exactly what Eruku made (untouched pixels)
     debug_out/raw_vs_ours/ours/   the same line after our code, cut from the page as stored in the PDF
     debug_out/raw_vs_ours/side/   both, one above the other, same size
     debug_out/raw_vs_ours/new/    the full new pipeline (best references + retry of broken lines)
     debug_out/raw_vs_ours/three/  all three for each sentence
     summary.txt                   breaks and read-back error for both
GPU time is added to the app's monthly budget counter like any other job.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modal  # noqa: E402

from server.modal_app import DATA, MODELS, data_vol, jobs_dict, models_vol, writer_image

app = modal.App("handwriting-inktest")

TEXTS = [
    "The quick brown fox jumps over the lazy dog",
    "Artificial Intelligence (AI) is one of the most",
    "enables machines and computers to perform tasks",
    "used in many fields, including education,",
    "identify diseases and analyze medical reports.",
    "process large amounts of information quickly and",
]
TRIES = 3


def experiment(fe, read, profile, texts=TEXTS, tries=TRIES, n_refs=3) -> dict:
    """The comparison itself (model in, numbers + pictures out); no Modal, so it can be tested on CPU."""
    import numpy as np
    from PIL import Image

    from ml.debug.stages import contact_sheet
    from ml.generate.line_writer import cer
    from ml.generate.postprocess import pieces_per_letter, remove_trailing_specks, restore_ink

    def finish(raw, text):
        img = restore_ink(remove_trailing_specks(raw.image, text))
        return img, pieces_per_letter(img, text), cer(read(img), text), raw.stopped

    # the target: how many pieces per letter the writer's own reference lines have
    base = [pieces_per_letter(Image.open(r.image_path), r.transcription)
            for r in profile.reference_lines if r.transcription]
    baseline = float(np.median(base)) if base else float("nan")

    rows, sheets = [], {}
    for r in profile.reference_lines[:n_refs]:
        ref_img = Image.open(r.image_path)
        out_b = fe.generate(fe.style_latents(ref_img, sample=False), texts)
        out_a = [fe.generate(fe.style_latents(ref_img, sample=True), texts) for _ in range(tries)]
        for i, text in enumerate(texts):
            a = [finish(out_a[k][i], text) for k in range(tries)]
            b = finish(out_b[i], text)
            best = min(a, key=lambda x: (x[1] + (0 if x[3] else 9), x[2]))   # fewest breaks; must stop
            for name, res in (("A current", a[0]), ("B no noise", b), (f"C best of {tries}", best)):
                rows.append({"ref": r.id, "text": i, "variant": name, "breaks": round(res[1], 3),
                             "cer": round(res[2], 3), "stopped": res[3]})
            sheet = contact_sheet([(f"A current ({r.id})", a[0][0]), ("B no noise", b[0]),
                                   (f"C best of {tries}", best[0])], height=110, width=1400)
            buf = io.BytesIO()
            sheet.save(buf, format="PNG")
            sheets[f"s{i}_{r.id}.png"] = buf.getvalue()

    summary = [f"writer's own lines: {baseline:.3f} pieces per letter (the target)", ""]
    for name in ("A current", "B no noise", f"C best of {tries}"):
        rs = [x for x in rows if x["variant"] == name]
        summary.append(f"{name:<12}  breaks {np.mean([x['breaks'] for x in rs]):.3f}   "
                       f"cer {np.mean([x['cer'] for x in rs]):.3f}   "
                       f"didn't stop {sum(not x['stopped'] for x in rs)}/{len(rs)}")
    return {"summary": summary, "rows": rows, "sheets": sheets}


def compare_raw_vs_ours(fe, read, profile, texts=TEXTS, n_refs=3) -> dict:
    """Each line once, as the live site makes it; Eruku's untouched image next to our final one."""
    import numpy as np
    from PIL import Image

    import copy

    from ml.debug.stages import contact_sheet, on_page, trace_generated
    from ml.generate.line_writer import cer, rank_references, write_lines
    from ml.generate.postprocess import pieces_per_letter

    def png(img) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    rows, files = [], {}
    for r in profile.reference_lines[:n_refs]:
        outs = fe.generate(fe.style_latents(Image.open(r.image_path), sample=True), texts)  # as the site does
        for i, (text, raw) in enumerate(zip(texts, outs)):
            stages = dict(trace_generated(raw.image, text, profile))
            cleaned = stages["6a after ink clean-up"]
            final = stages["7b after saving the PDF"]                  # as stored in the PDF (300 dpi)
            raw_img = raw.image.convert("L")
            rows.append({"ref": r.id, "text": i,
                         "raw_breaks": round(pieces_per_letter(raw_img, text), 3),
                         "ours_breaks": round(pieces_per_letter(cleaned, text), 3),
                         "raw_cer": round(cer(read(raw_img), text), 3),
                         "ours_cer": round(cer(read(cleaned), text), 3)})
            name = f"s{i}_{r.id}.png"
            files[f"raw/{name}"] = png(raw_img)
            files[f"ours/{name}"] = png(final)
            files[f"side/{name}"] = png(contact_sheet(
                [("ERUKU ITSELF (untouched)", raw_img), ("AFTER OUR CODE (as in the PDF)", final)],
                height=150, width=1500))
            files[f"side/zoom_{name}"] = png(contact_sheet(
                [("ERUKU ITSELF (untouched)", raw_img), ("AFTER OUR CODE (as in the PDF)", final)],
                height=300, width=1500, zoom_crop=(0.0, 0.4)))

    # the full new pipeline: rank references (in memory only; the saved profile is not changed),
    # then write every sentence with ranking + break-aware retries, exactly as the site will
    ranked = copy.deepcopy(profile)
    rank_references(fe, ranked, read)
    new_lines = write_lines(fe, ranked, list(texts), read_fn=read, log=print)
    new_rows = []
    for i, (text, g) in enumerate(zip(texts, new_lines)):
        if g is None:
            continue
        final = on_page(g.image, text, ranked)
        new_rows.append({"text": i, "ref": g.reference_id, "tries": g.attempts,
                         "new_breaks": round(pieces_per_letter(g.image, text), 3), "new_cer": g.cer})
        name = f"s{i}.png"
        files[f"new/{name}"] = png(final)
        raw_old = Image.open(io.BytesIO(files[f"raw/s{i}_{profile.reference_lines[0].id}.png"]))
        ours_old = Image.open(io.BytesIO(files[f"ours/s{i}_{profile.reference_lines[0].id}.png"]))
        for prefix, kw in (("", {"height": 130}), ("zoom_", {"height": 280, "zoom_crop": (0.0, 0.4)})):
            files[f"three/{prefix}{name}"] = png(contact_sheet(
                [("1 ERUKU ITSELF (old first reference)", raw_old),
                 ("2 + INK CLEAN-UP (same line)", ours_old),
                 (f"3 + BEST REFERENCE + RETRY (ref {g.reference_id}, {g.attempts} tries)", final)],
                width=1500, **kw))
    rows += [dict(r, variant="new") for r in new_rows]

    def avg(k):
        return float(np.mean([x[k] for x in rows if k in x]))
    summary = [f"{len(texts) * n_refs} lines, each written once by Eruku (as on the live site)", "",
               "                    breaks (pieces/letter)   read-back error",
               f"Eruku itself        {avg('raw_breaks'):.3f}                    {avg('raw_cer'):.3f}",
               f"after our code      {avg('ours_breaks'):.3f}                    {avg('ours_cer'):.3f}",
               f"+ best reference + retry   {avg('new_breaks'):.3f}             {avg('new_cer'):.3f}"
               f"   ({sum(x['tries'] > 1 for x in new_rows)}/{len(new_rows)} lines needed a retry)",
               "(your own handwriting: see the first run, 0.817 pieces/letter)", "",
               f"ink clean-up: fewer breaks in {sum(x['ours_breaks'] < x['raw_breaks'] for x in rows if 'raw_breaks' in x)}"
               f"/{len(texts) * n_refs} lines, more in {sum(x['ours_breaks'] > x['raw_breaks'] for x in rows if 'raw_breaks' in x)}",
               "references ranked: " + ", ".join(f"{l.id} {l.gen_score}" for l in sorted(
                   (l for l in ranked.reference_lines if l.gen_score is not None), key=lambda l: l.gen_score or 0)[:5])]
    return {"summary": summary, "rows": rows, "files": files}


@app.function(image=writer_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=15 * 60)
def run_compare(uid: str) -> dict:
    import json

    import torch
    from transformers import AutoModel, TrOCRProcessor, VisionEncoderDecoderModel

    from ml.generate.eruku_fast import FastEruku
    from ml.style.profile import load_profile
    from server.jobs import JobStore

    t_start = time.time()
    try:
        cur = json.loads((Path(DATA) / "users" / uid / "current.json").read_text())
        profile = load_profile(Path(cur["profile_dir"]) / "profile.json")
        proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
        trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to("cuda").eval()
        fe = FastEruku(AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True)
                       .to("cuda").eval())

        def read(img):
            with torch.inference_mode():
                pv = proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to("cuda")
                ids = trocr.generate(pv, max_new_tokens=96)
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

        res = compare_raw_vs_ours(fe, read, profile)
        lines = res["summary"] + ["", f"took {time.time() - t_start:.0f}s on the GPU", ""]
        lines += [json.dumps(x) for x in res["rows"]]
        return {"summary": "\n".join(lines), "files": res["files"]}
    finally:
        JobStore(jobs_dict).add_gpu_seconds("writer", time.time() - t_start, idle=False)   # counts toward the cap


@app.function(image=writer_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=15 * 60)
def run(uid: str) -> dict:
    import json

    import torch
    from transformers import AutoModel, TrOCRProcessor, VisionEncoderDecoderModel

    from ml.generate.eruku_fast import FastEruku
    from ml.style.profile import load_profile
    from server.jobs import JobStore

    t_start = time.time()
    try:
        cur = json.loads((Path(DATA) / "users" / uid / "current.json").read_text())
        profile = load_profile(Path(cur["profile_dir"]) / "profile.json")
        proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
        trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to("cuda").eval()
        fe = FastEruku(AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True)
                       .to("cuda").eval())
        t_loaded = time.time()

        def read(img):
            with torch.inference_mode():
                pv = proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to("cuda")
                ids = trocr.generate(pv, max_new_tokens=96)
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

        torch.manual_seed(0)
        res = experiment(fe, read, profile)
        lines = res["summary"] + ["", f"model load {t_loaded - t_start:.0f}s, "
                                      f"experiment {time.time() - t_loaded:.0f}s", ""]
        lines += [json.dumps(x) for x in res["rows"]]
        return {"summary": "\n".join(lines), "sheets": res["sheets"]}
    finally:
        JobStore(jobs_dict).add_gpu_seconds("writer", time.time() - t_start, idle=False)   # counts toward the cap


@app.local_entrypoint()
def main(uid: str):
    out = Path("debug_out/gpu_test")
    out.mkdir(parents=True, exist_ok=True)
    res = run.remote(uid)
    (out / "summary.txt").write_text(res["summary"])
    for name, data in res["sheets"].items():
        (out / name).write_bytes(data)
    print(res["summary"].split('\n{"')[0])
    print(f"\npictures and full numbers in {out}/")


@app.local_entrypoint()
def compare(uid: str):
    out = Path("debug_out/raw_vs_ours")
    for sub in ("raw", "ours", "side", "new", "three"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    res = run_compare.remote(uid)
    (out / "summary.txt").write_text(res["summary"])
    for name, data in res["files"].items():
        (out / name).write_bytes(data)
    print(res["summary"].split('\n{"')[0])
    print(f"\npictures in {out}/raw (Eruku itself), {out}/ours (after ink clean-up), {out}/new (full new pipeline)")
    print(f"compare all three for each sentence in {out}/three/")
