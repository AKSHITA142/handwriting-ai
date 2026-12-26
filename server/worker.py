"""What the GPU containers do for each job. No Modal code here, so it runs in local tests too.

Storage layout (a Modal Volume mounted at DATA, shared by API and workers):
    users/<uid>/uploads/<job>/page_N.jpg       handwriting pages as uploaded
    users/<uid>/profiles/<job>/                 profile.json + lines/*.png + sample.png
    users/<uid>/current.json                    {"profile_dir": ...}  -> the profile in use
    users/<uid>/current_new.json                the same for the new pipeline; its profile folder holds
                                                hand.json, refs/, samples/ and pick.json (the chosen sample)
    users/<uid>/outputs/<job>.pdf               generated PDFs
    users/<uid>/content/<job>/<file>            files sent for OCR
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from server import limits
from server.jobs import JobStore

CURRENT = {"new": ("current_new.json", "hand.json"), "old": ("current.json", "profile.json")}
SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog"


def user_dir(data: Path, uid: str) -> Path:
    return Path(data) / "users" / uid


def current_profile_dir(data: Path, uid: str) -> Path | None:
    current, needed = CURRENT[limits.PIPELINE]
    f = user_dir(data, uid) / current
    if not f.exists():
        return None
    d = Path(json.loads(f.read_text())["profile_dir"])
    return d if (d / needed).exists() else None


def picked(profile_dir: Path) -> dict | None:
    """The writing sample in use: {"sample": "B", "by": "user" or "timer"}. None = not chosen yet."""
    f = profile_dir / "pick.json"
    return json.loads(f.read_text()) if f.exists() else None


def pick(profile_dir: Path, sample: str, by: str) -> None:
    (profile_dir / "pick.json").write_text(json.dumps({"sample": sample, "by": by}))


def open_image(path: str | Path) -> Image.Image:
    if str(path).lower().endswith(".heic"):
        from pillow_heif import register_heif_opener
        register_heif_opener()
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _friendly(e: Exception) -> str:
    msg = str(e)
    if "CUDA out of memory" in msg:
        return "The server ran out of GPU memory. Please try a shorter text."
    return "Something went wrong on our side. Please try again." if not isinstance(e, ValueError) else msg


def _run(store: JobStore, job_id: str, body: Callable[[], tuple[dict, str]], worker: str) -> None:
    t0 = time.time()
    try:
        result, message = body()
        store.finish(job_id, result, message)
    except Exception as e:                                   # always leave the job in a final state
        traceback.print_exc()
        store.fail(job_id, _friendly(e))
    finally:
        store.add_gpu_seconds(worker, time.time() - t0)      # counts toward the monthly budget


# ---------------------------------------------------------------------------------------------
def profile_job(store: JobStore, job_id: str, uid: str, page_paths: list[str], data: Path,
                read_fn, fe) -> None:
    """Pages -> style profile + one sample line, then make it the user's current profile."""
    from ml.style.profile import build_profile

    def body():
        store.progress(job_id, 0.05, "Finding the lines on your pages")
        pages = [(f"page{k + 1}", open_image(p)) for k, p in enumerate(page_paths)]
        out = user_dir(data, uid) / "profiles" / job_id
        profile, lines = build_profile(uid, pages, out, read_fn=read_fn)
        good = sum(l.verdict == "good" for l in lines)
        if good < limits.PROFILE_MIN_GOOD_LINES or len(profile.reference_lines) < limits.PROFILE_MIN_REFERENCES:
            raise ValueError(f"We could read only {good} clear lines. Upload {limits.PROFILE_MIN_PAGES}-5 full "
                             "pages, photographed straight from above in good light, with the whole page in view.")
        store.progress(job_id, 0.65, "Testing which of your lines Eruku writes best from")
        from ml.generate.line_writer import choose_page_references, rank_references
        from ml.generate.postprocess import remove_trailing_specks, restore_ink
        from ml.style.profile import save_profile
        rank_references(fe, profile, read_fn, log=lambda m: print(f"[{job_id}] {m}"))
        save_profile(profile, out / "profile.json")
        store.progress(job_id, 0.9, "Writing a sample line in your handwriting")
        ref = choose_page_references(profile, [SAMPLE_TEXT], 1)[0]
        raw = fe.generate(fe.style_latents(Image.open(ref.image_path)), [SAMPLE_TEXT])[0]
        restore_ink(remove_trailing_specks(raw.image, SAMPLE_TEXT)).save(out / "sample.png")
        missing = "".join(ch for ch in profile.missing_chars if ch.islower() or ch.isdigit())
        result = {
            "lines_found": len(lines), "good_lines": good, "references": len(profile.reference_lines),
            "missing_chars": missing,
            "metrics": {"slant_deg": round(profile.slant_deg, 1), "x_height_px": round(profile.x_height_px, 1),
                        "char_width_px": round(profile.avg_char_width_px, 1)},
            "warnings": ([f"These never appeared in your pages, so they may look less like yours: {' '.join(missing)}"]
                         if missing else []),
            "sample_url": "/me/profile/sample.png",
        }
        (out / "summary.json").write_text(json.dumps(result))
        (user_dir(data, uid) / "current.json").write_text(json.dumps({"profile_dir": str(out), "job": job_id}))
        return result, "Your handwriting profile is ready"

    _run(store, job_id, body, "writer")


def hand_job(store: JobStore, job_id: str, uid: str, page_paths: list[str], data: Path, reader, fe,
             read_pages: Callable[[], list[list[str]]] | None = None) -> None:
    """New pipeline: photos -> up to four writing samples, one of them recommended."""
    from ml.handwriting.learn import learn

    def body():
        out = user_dir(data, uid) / "profiles" / job_id
        hand = learn([open_image(p) for p in page_paths], fe, reader, out,
                     progress=lambda f, m: store.progress(job_id, f, m), log=lambda m: print(f"[{job_id}] {m}"),
                     read_pages=read_pages)
        names = list(hand["samples"])
        result = {
            "lines_found": hand["lines"], "good_lines": hand["lines"], "references": len(names), "missing_chars": "",
            "warnings": [] if hand["blue_pen"] else ["This does not look like blue pen. Writing in blue pen on a "
                                                     "clean page gives the best result."],
            "samples": [{"name": n, "url": f"/me/profile/samples/{n}.png"} for n in names],
            "recommended": hand["recommended"], "sample_url": "/me/profile/sample.png",
        }
        (out / "summary.json").write_text(json.dumps(result))
        (user_dir(data, uid) / CURRENT["new"][0]).write_text(json.dumps({"profile_dir": str(out), "job": job_id}))
        return result, "Your writing samples are ready"

    _run(store, job_id, body, "writer")


def choose_job(store: JobStore, job_id: str, start_writing: Callable[[str | None], str]) -> None:
    """Wait for the user's choice, without a GPU. Nobody chose in time: the recommended sample (None) is used."""
    try:
        while not store.chosen(job_id) and store.seconds_left(store.get(job_id)) > -1:      # a last click still counts
            time.sleep(0.5)
            if store.get(job_id)["status"] != "choosing":                                    # given up on meanwhile
                return
        store.update(job_id, status="queued", message="Waiting for a free GPU")
        store.s[f"call:{job_id}"] = start_writing(store.chosen(job_id))
    except Exception:
        traceback.print_exc()
        store.fail(job_id, "Could not start the job. Please try again.")


def scanned_page(data: Path, uid: str, template: str):
    """The user's own notebook page, straight and clean; None for our papers and for pages saved before the scan."""
    if not template.startswith("custom:"):
        return None
    from ml.own_page.saved import load_page
    return load_page(user_dir(data, uid) / "pages" / template[7:])


def page_of(data: Path, uid: str, template: str):
    """A template's name, or the user's own notebook page as a template."""
    if not template.startswith("custom:"):
        return template
    from ml.layout.custom_page import load_custom_page
    return load_custom_page(user_dir(data, uid) / "pages" / template[7:])


def write_job(store: JobStore, job_id: str, uid: str, text: str, template: str, sample: str | None, data: Path,
              fe) -> None:
    """New pipeline: text -> PDF in the writing of the chosen sample; without a choice, the recommended one."""
    from ml.handwriting.document import eruku_lines, make_document, parts_of
    from ml.handwriting.learn import load_hand, reference
    from ml.handwriting.writer import write
    from ml.layout.compose import save_pdf
    from ml.own_page.place import write_on

    def body():
        t0, pdir = time.time(), current_profile_dir(data, uid)
        if pdir is None:
            raise ValueError("Please upload your handwriting pages first.")
        name = sample or (picked(pdir) or {}).get("sample") or load_hand(pdir)["recommended"]
        if not picked(pdir):
            pick(pdir, name, "timer")
        store.progress(job_id, 0.02, "Planning the pages")
        parts = parts_of(text)
        texts = eruku_lines(parts)
        if not texts:
            raise ValueError("There is no text to write.")
        own = scanned_page(data, uid, template)                  # a missing page shows before Eruku writes

        def progress(done, total):
            store.progress(job_id, 0.02 + 0.88 * done / total, f"Writing line {done} of {total}")

        store.progress(job_id, 0.02, f"Writing {len(texts)} lines")
        images = write(fe, *reference(pdir, name), texts, progress=progress, log=lambda m: print(f"[{job_id}] {m}"))
        store.progress(job_id, 0.92, "Putting the writing on the pages")
        if own:
            pages, _ = write_on(own, images, parts)
        else:
            pages, _ = make_document(images, parts, page_of(data, uid, template))
        out = user_dir(data, uid) / "outputs" / f"{job_id}.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        save_pdf(pages, out)
        return {"pages": len(pages), "lines": len(texts), "seconds": round(time.time() - t0, 1), "sample": name,
                "pdf_url": f"/jobs/{job_id}/pdf"}, "Your handwritten PDF is ready"

    _run(store, job_id, body, "writer")


def generate_job(store: JobStore, job_id: str, uid: str, text: str, template: str, data: Path,
                 read_fn, fe) -> None:
    from ml.pipeline import text_to_pdf
    from ml.style.profile import load_profile

    def body():
        pdir = current_profile_dir(data, uid)
        if pdir is None:
            raise ValueError("Please upload your handwriting pages first.")
        profile = load_profile(pdir / "profile.json")
        if not any(l.gen_score is not None for l in profile.reference_lines):
            # profile made before reference ranking existed: rank once (~10 s), then keep it
            from ml.generate.line_writer import rank_references
            from ml.style.profile import save_profile
            store.progress(job_id, 0.02, "Getting to know your handwriting (first time only)")
            rank_references(fe, profile, read_fn, log=lambda m: print(f"[{job_id}] {m}"))
            save_profile(profile, pdir / "profile.json")
        out = user_dir(data, uid) / "outputs" / f"{job_id}.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        store.progress(job_id, 0.02, "Planning the pages")

        def progress(done, total):
            store.progress(job_id, 0.05 + 0.85 * done / max(total, 1), f"Writing line {min(done, total)} of {total}")

        r = text_to_pdf(text, profile, fe, str(out), template=page_of(data, uid, template), read_fn=read_fn, progress=progress,
                        log=lambda m: print(f"[{job_id}] {m}"))
        result = {"pages": r["pages"], "lines": r["lines"], "seconds": r["seconds_total"],
                  "mean_cer": r["mean_cer"], "pdf_url": f"/jobs/{job_id}/pdf"}
        return result, "Your handwritten PDF is ready"

    _run(store, job_id, body, "writer")


def ocr_job(store: JobStore, job_id: str, path: str, pipeline) -> None:
    from ml.content.blocks import blocks_to_text
    from ml.content.extract import extract

    def body():
        store.progress(job_id, 0.1, "Reading your file")
        ex = extract(path=path, ocr_pipeline=pipeline)
        return extraction_result(ex, blocks_to_text), "Text extracted"

    _run(store, job_id, body, "reader")


def extraction_result(ex, blocks_to_text) -> dict:
    """Same shape for instant (text / digital PDF) and OCR extraction. `text` goes into the app's
    editable preview box; whatever the user confirms is sent to /generate."""
    return {"text": blocks_to_text(ex.writable), "source": ex.source, "pages": ex.pages,
            "skipped": ex.skipped, "notes": ex.notes, "seconds": round(ex.seconds, 1)}
