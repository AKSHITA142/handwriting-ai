"""The HTTP API the Next.js app calls. All long work runs as a job:

    POST /me/profile     (2-8 page photos)        -> job  (GPU: build style profile + sample line)
    POST /extract        (text, PDF or image)     -> result now (text, digital PDF) or job (photo/scan: OCR)
    POST /generate       {text, template}         -> job  (GPU: handwriting PDF)
    GET  /jobs/{id}                               -> status, progress 0..1, message, result
    GET  /jobs/{id}/pdf                           -> the PDF
    GET  /me                                      -> profile summary + running job
    GET  /me/profile/sample.png                   -> sample line in the user's handwriting
    GET  /me/profile/samples/{A}.png              -> one of the writing samples to choose from
    POST /me/profile/pick     {sample}            -> use this sample from now on
    POST /jobs/{id}/seen                          -> the samples are on the screen: the time to choose starts
    POST /jobs/{id}/choose    {sample}            -> write with this sample, now
    POST /warmup                                  -> start a GPU early (no job)
    GET  /me/pages                                -> the user's own blank notebook pages
    POST /me/pages       (1 photo of a blank page)-> cropped, straightened, lines + margin found (CPU, now)
    GET  /me/pages/{id}/thumb.jpg                 -> small preview
    DELETE /me/pages/{id}
"""
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Protocol

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from server import alerts, limits
from server.auth import AuthError, user_from_header
from server.jobs import JobStore, LimitError
from server.worker import current_profile_dir, extraction_result, open_image, pick, picked, user_dir

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".bmp", ".tif", ".tiff"}


class Backend(Protocol):
    data: Path
    def before_read(self) -> None: ...           # see other containers' writes (Modal: volume.reload)
    def after_write(self) -> None: ...           # publish our writes (Modal: volume.commit)
    def spawn(self, kind: str, job_id: str, **kw) -> str | None: ...    # start GPU work, return call id
    def call_state(self, call_id: str) -> tuple[str, str]: ...          # ("running"|"finished"|"failed", msg)
    def cancel(self, call_id: str) -> None: ...                         # stop GPU work we gave up on


PAGE_ID = re.compile(r"[0-9a-f]{12}")


class GenerateIn(BaseModel):
    text: str
    template: str = "ruled"


class SampleIn(BaseModel):
    sample: str


def create_app(backend: Backend, store: JobStore) -> FastAPI:
    app = FastAPI(title="Handwriting API", version="1.0")
    store.on_stale = lambda job: store.call_of(job) and backend.cancel(store.call_of(job))
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    def current_user(authorization: str | None = Header(default=None)) -> str:
        try:
            return user_from_header(authorization)
        except AuthError as e:
            raise HTTPException(401, str(e))

    def gpu_available() -> bool:
        alerts.check(store)                  # emails the owner at 50% / 80% / 100% of the budget
        return store.spend_this_month() < limits.MONTHLY_GPU_BUDGET_USD

    def gpu_job(uid: str, kind: str, spawn_kw: dict, call: str | None = None, **fields) -> dict:
        """call: the work to start, if it is not called like the kind of job; fields: of the new job."""
        alerts.check(store)
        if store.active(uid):
            raise HTTPException(409, "You already have a job running. Please wait for it to finish.")
        try:
            store.check_budget()
        except LimitError as e:
            raise HTTPException(503, str(e))
        try:
            store.take(uid, kind)
        except LimitError as e:
            raise HTTPException(429, str(e))
        job = store.create(uid, kind, **fields)
        store.set_active(uid, job["id"])
        backend.after_write()
        try:
            call_id = backend.spawn(call or kind, job["id"], uid=uid, **spawn_kw)
        except Exception:
            store.fail(job["id"], "Could not start the job. Please try again.")
            raise HTTPException(503, "Could not start the job. Please try again.")
        return store.public(store.update(job["id"], call_id=call_id))

    async def read_upload(f: UploadFile) -> bytes:
        data = await f.read(limits.MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > limits.MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{f.filename}: files must be under {limits.MAX_UPLOAD_MB} MB.")
        if not data:
            raise HTTPException(400, f"{f.filename}: the file is empty.")
        return data

    def save_image(data: bytes, name: str, dest: Path) -> Path:
        tmp = dest.with_suffix(Path(name).suffix.lower() or ".img")
        tmp.write_bytes(data)
        try:
            img = open_image(tmp)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise HTTPException(400, f"{name}: this is not an image we can open.")
        s = limits.MAX_IMAGE_SIDE / max(img.size)
        if s < 1:
            img = img.resize((round(img.width * s), round(img.height * s)))
        out = dest.with_suffix(".jpg")
        img.save(out, quality=92)
        if tmp != out:
            tmp.unlink(missing_ok=True)
        return out

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/warmup")
    def warmup(uid: str = Depends(current_user)):
        """Called when the user opens the write page, so the GPU is ready by the time they press
        Generate (a cold start takes 1-2 minutes). Costs nothing if a GPU is already up."""
        if not gpu_available():
            return {"ok": False}
        try:
            backend.spawn("warm", "", uid=uid)
        except Exception:
            pass
        return {"ok": True}

    @app.get("/me")
    def me(uid: str = Depends(current_user)):
        backend.before_read()
        pdir = current_profile_dir(backend.data, uid)
        summary = json.loads((pdir / "summary.json").read_text()) if pdir and (pdir / "summary.json").exists() else None
        if summary and limits.PIPELINE == "new":
            chosen = picked(pdir) or {}
            summary |= {"pick": chosen.get("sample"), "picked_by": chosen.get("by")}
        active = store.active(uid)
        return {"user": uid, "profile": summary, "active_job": store.public(active) if active else None,
                "gpu_available": gpu_available(),
                "limits": {"max_text_chars": limits.MAX_TEXT_CHARS, "templates": list(limits.TEMPLATES),
                           "profile_pages": [limits.PROFILE_MIN_PAGES, limits.PROFILE_MAX_PAGES]}}

    @app.post("/me/profile")
    async def upload_profile(pages: list[UploadFile] = File(...), uid: str = Depends(current_user)):
        if not limits.PROFILE_MIN_PAGES <= len(pages) <= limits.PROFILE_MAX_PAGES:
            raise HTTPException(400, f"Upload {limits.PROFILE_MIN_PAGES} to {limits.PROFILE_MAX_PAGES} pages "
                                     "of your handwriting.")
        if store.active(uid):
            raise HTTPException(409, "You already have a job running. Please wait for it to finish.")
        folder = user_dir(backend.data, uid) / "uploads" / uuid.uuid4().hex[:12]
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for k, f in enumerate(pages):
            if Path(f.filename or "").suffix.lower() not in IMAGE_EXT:
                raise HTTPException(400, f"{f.filename}: upload photos (JPG, PNG or HEIC).")
            paths.append(str(save_image(await read_upload(f), f.filename, folder / f"page_{k + 1}")))
        return gpu_job(uid, "profile", {"page_paths": paths})

    @app.get("/me/profile/sample.png")
    def profile_sample(uid: str = Depends(current_user)):
        backend.before_read()
        pdir = current_profile_dir(backend.data, uid)
        if pdir and limits.PIPELINE == "new":
            name = (picked(pdir) or {}).get("sample") or json.loads((pdir / "hand.json").read_text())["recommended"]
            return FileResponse(pdir / "samples" / f"{name}.png", media_type="image/png")
        if not pdir or not (pdir / "sample.png").exists():
            raise HTTPException(404, "No handwriting profile yet.")
        return FileResponse(pdir / "sample.png", media_type="image/png")

    # ---- the writing samples to choose from (new pipeline) -----------------------------------
    def sample_dir(uid: str, name: str) -> Path:
        """The profile this sample belongs to."""
        backend.before_read()
        pdir = current_profile_dir(backend.data, uid)
        if limits.PIPELINE != "new" or not pdir or name not in json.loads((pdir / "hand.json").read_text())["samples"]:
            raise HTTPException(404, "There is no such writing sample.")
        return pdir

    @app.get("/me/profile/samples/{name}.png")
    def one_sample(name: str, uid: str = Depends(current_user)):
        return FileResponse(sample_dir(uid, name) / "samples" / f"{name}.png", media_type="image/png")

    @app.post("/me/profile/pick")
    def pick_sample(body: SampleIn, uid: str = Depends(current_user)):
        pdir = sample_dir(uid, body.sample)
        if store.active(uid):
            raise HTTPException(409, "Please wait until your running job is finished.")
        pick(pdir, body.sample, "user")
        backend.after_write()
        return {"ok": True}

    def choosing_job(job_id: str, uid: str) -> dict:
        job = store.get(job_id) if re.fullmatch(r"[0-9a-f]{16}", job_id) else None
        if not job or job["user"] != uid:
            raise HTTPException(404, "Job not found.")
        return job

    @app.post("/jobs/{job_id}/seen")
    def samples_seen(job_id: str, uid: str = Depends(current_user)):
        job = choosing_job(job_id, uid)
        if job["status"] == "choosing":
            store.samples_seen(job_id)
        return store.public(job)

    @app.post("/jobs/{job_id}/choose")
    def choose_sample(job_id: str, body: SampleIn, uid: str = Depends(current_user)):
        job, pdir = choosing_job(job_id, uid), sample_dir(uid, body.sample)
        if job["status"] != "choosing":
            raise HTTPException(409, "Writing has already started. You can change the writing sample afterwards.")
        store.choose(job_id, body.sample)
        pick(pdir, body.sample, "user")
        backend.after_write()
        return store.public(job)

    # ---- the user's own blank notebook pages -------------------------------------------------
    def pages_dir(uid: str) -> Path:
        return user_dir(backend.data, uid) / "pages"

    def list_pages(uid: str) -> list[dict]:
        out = []
        root = pages_dir(uid)
        for d in sorted(root.iterdir() if root.exists() else [], key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "page.json").exists():
                info = json.loads((d / "page.json").read_text())["info"]
                out.append({"id": d.name, "template": f"custom:{d.name}", "ruled": info["ruled"],
                            "lines": info["lines"], "thumb_url": f"/me/pages/{d.name}/thumb.jpg"})
        return out

    @app.get("/me/pages")
    def get_pages(uid: str = Depends(current_user)):
        backend.before_read()
        return {"pages": list_pages(uid)}

    @app.post("/me/pages")
    async def add_page(file: UploadFile = File(...), uid: str = Depends(current_user)):
        from ml.own_page.saved import save_page
        from ml.own_page.scan import PageProblem, scan
        if Path(file.filename or "").suffix.lower() not in IMAGE_EXT:
            raise HTTPException(400, "Upload a photo of a blank notebook page (JPG, PNG or HEIC).")
        data = await read_upload(file)
        try:
            store.take(uid, "page")
        except LimitError as e:
            raise HTTPException(429, str(e))
        tmp = user_dir(backend.data, uid) / "uploads" / f"page_{uuid.uuid4().hex[:8]}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        img_path = save_image(data, file.filename or "page.jpg", tmp)
        try:
            scanned = await run_in_threadpool(lambda: scan(open_image(img_path)))     # seconds: others must not wait
        except PageProblem as e:
            raise HTTPException(400, str(e))
        except Exception:
            raise HTTPException(400, "We could not read this photo. Try another one.")
        finally:
            img_path.unlink(missing_ok=True)
        backend.before_read()
        page_id = uuid.uuid4().hex[:12]
        info = save_page(pages_dir(uid) / page_id, scanned)
        import shutil
        for old in list_pages(uid)[limits.MAX_CUSTOM_PAGES:]:
            shutil.rmtree(pages_dir(uid) / old["id"], ignore_errors=True)
        backend.after_write()
        page = next(p for p in list_pages(uid) if p["id"] == page_id)
        page["note"] = (f"Your page is cropped and straightened. We found {info['lines']} lines"
                        f"{' and the margin' if info['margin'] else ''}; your writing will sit on them." if info["ruled"] else
                        "Your page is cropped and straightened. No printed lines found, so we'll write on it like plain paper.")
        return page

    @app.get("/me/pages/{page_id}/thumb.jpg")
    def page_thumb(page_id: str, uid: str = Depends(current_user)):
        backend.before_read()
        f = pages_dir(uid) / page_id / "thumb.jpg"
        if not PAGE_ID.fullmatch(page_id) or not f.exists():
            raise HTTPException(404, "Page not found.")
        return FileResponse(f, media_type="image/jpeg")

    @app.delete("/me/pages/{page_id}")
    def delete_page(page_id: str, uid: str = Depends(current_user)):
        import shutil
        backend.before_read()
        d = pages_dir(uid) / page_id
        if not PAGE_ID.fullmatch(page_id) or not d.exists():
            raise HTTPException(404, "Page not found.")
        shutil.rmtree(d, ignore_errors=True)
        backend.after_write()
        return {"ok": True}

    @app.post("/extract")
    async def extract_content(text: str | None = Form(default=None), file: UploadFile | None = File(default=None),
                              uid: str = Depends(current_user)):
        from ml.content.blocks import blocks_to_text
        from ml.content.extract import extract
        if (text is None) == (file is None):
            raise HTTPException(400, "Send either text or one file.")
        if text is not None:
            if not text.strip():
                raise HTTPException(400, "The text is empty.")
            return {"status": "done", "result": extraction_result(extract(text=text), blocks_to_text)}

        name = file.filename or "upload"
        ext = Path(name).suffix.lower()
        data = await read_upload(file)
        if ext in (".txt", ".md"):
            return {"status": "done",
                    "result": extraction_result(extract(text=data.decode("utf-8", "replace")), blocks_to_text)}
        folder = user_dir(backend.data, uid) / "content" / uuid.uuid4().hex[:12]
        folder.mkdir(parents=True, exist_ok=True)
        if ext == ".pdf":
            path = folder / "input.pdf"
            path.write_bytes(data)
            from ml.content.pdf_digital import extract_pdf_digital
            try:
                blocks, scanned, n, notes = extract_pdf_digital(str(path))
            except Exception:
                raise HTTPException(400, f"{name}: this PDF could not be opened.")
            if n > 30:
                raise HTTPException(400, f"This PDF has {n} pages; the limit is 30. Upload only the pages you need.")
            if not scanned:                                       # digital PDF: instant, no GPU
                try:
                    store.take(uid, "ocr")
                except LimitError as e:
                    raise HTTPException(429, str(e))
                return {"status": "done", "result": extraction_result(extract(path=str(path)), blocks_to_text)}
        elif ext in IMAGE_EXT:
            path = save_image(data, name, folder / "input")
        else:
            raise HTTPException(400, "Upload a PDF, a photo/screenshot, or paste text.")
        return gpu_job(uid, "ocr", {"path": str(path)})

    @app.post("/generate")
    def generate(body: GenerateIn, uid: str = Depends(current_user)):
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "There is no text to write.")
        if len(text) > limits.MAX_TEXT_CHARS:
            raise HTTPException(400, f"The text is too long ({len(text)} characters). The limit is "
                                     f"{limits.MAX_TEXT_CHARS} (about 5 pages). Split it into parts.")
        backend.before_read()
        if body.template.startswith("custom:"):
            page_id = body.template[7:]
            if not PAGE_ID.fullmatch(page_id) or not (pages_dir(uid) / page_id / "page.json").exists():
                raise HTTPException(400, "That notebook page no longer exists. Choose another page.")
        elif body.template not in limits.TEMPLATES:
            raise HTTPException(400, f"Unknown template. Use one of: {', '.join(limits.TEMPLATES)}.")
        pdir = current_profile_dir(backend.data, uid)
        if pdir is None:
            raise HTTPException(400, "Please upload your handwriting pages first.")
        work = {"text": text, "template": body.template}
        if limits.PIPELINE == "old" or picked(pdir):
            return gpu_job(uid, "generate", work)
        if len(json.loads((pdir / "hand.json").read_text())["samples"]) == 1:      # nothing to choose from
            return gpu_job(uid, "generate", work)
        return gpu_job(uid, "generate", work, call="choose", status="choosing",
                       message="Choose the writing you like best")

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str, uid: str = Depends(current_user)):
        if not re.fullmatch(r"[0-9a-f]{16}", job_id):
            raise HTTPException(404, "Job not found.")
        job = store.get(job_id)
        if not job or job["user"] != uid:
            raise HTTPException(404, "Job not found.")
        if job["status"] in ("queued", "choosing", "running") and store.call_of(job):
            if store.give_up_if_stale(job):                        # e.g. the GPU worker keeps crashing at startup
                return store.public(store.get(job_id))
            state, msg = backend.call_state(store.call_of(job))
            if state == "failed":                                  # container crashed / timed out
                store.fail(job_id, "The job stopped unexpectedly. Please try again.")
                job = store.get(job_id)
        return store.public(job)

    @app.get("/jobs/{job_id}/pdf")
    def job_pdf(job_id: str, uid: str = Depends(current_user)):
        job = store.get(job_id) if re.fullmatch(r"[0-9a-f]{16}", job_id) else None
        if not job or job["user"] != uid or job["kind"] != "generate" or job["status"] != "done":
            raise HTTPException(404, "PDF not found.")
        backend.before_read()
        path = user_dir(backend.data, uid) / "outputs" / f"{job_id}.pdf"
        if not path.exists():
            raise HTTPException(404, "PDF not found.")
        return FileResponse(path, media_type="application/pdf", filename="handwritten_notes.pdf")

    return app
