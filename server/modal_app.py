"""Everything that runs on Modal. Deploy from the project root:

    modal deploy server/modal_app.py

Four containers, each with its own image:
    api     CPU  FastAPI (auth, limits, jobs, pasted text and digital PDFs)      always cheap
    Writer  T4   Eruku + TrOCR: build style profiles, write handwritten PDFs       PyTorch image
    PageReader T4 Qwen3-VL: what the photos of someone's writing say (needs a newer transformers than Eruku)
    Reader  T4   PaddleOCR-VL: photos, screenshots, scanned PDFs                  Paddle image, no PyTorch
They share a Volume (uploads, profiles, PDFs) and a Dict (job status). Model weights are cached in a
second Volume so they download once, not on every cold start.
"""
from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "handwriting"
DATA, MODELS = "/data", "/models"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("handwriting-data", create_if_missing=True)
models_vol = modal.Volume.from_name("handwriting-models", create_if_missing=True)
jobs_dict = modal.Dict.from_name("handwriting-jobs", create_if_missing=True)
secrets = [modal.Secret.from_name("handwriting-secrets")]

# Cost control: one container of each GPU worker. Extra jobs wait in Modal's queue (the app shows
# "Waiting for a free GPU"). Raise when there are more users and credit.
MAX_WRITERS, MAX_READERS = 1, 1
from server.limits import GPU_IDLE_SECONDS, PIPELINE, READER, READER_IDLE_SECONDS, READER_WAIT_SECONDS   # how long a GPU stays warm after the last job; new or old pipeline

writer_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "transformers==4.46.3", "diffusers==0.31.0", "huggingface_hub==0.34.3",
                 "einops>=0.7.0", "accelerate>=0.30", "sentencepiece", "opencv-python-headless", "numpy",
                 "pillow", "pillow-heif", "matplotlib")
    .env({"HF_HOME": f"{MODELS}/hf", "TOKENIZERS_PARALLELISM": "false",
          "HANDWRITING_PIPELINE": PIPELINE})
    .add_local_python_source("ml", "server")
)

page_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision", "transformers==4.57.1", "accelerate>=0.30", "pillow", "pillow-heif")
    .env({"HF_HOME": f"{MODELS}/hf"})
    .add_local_python_source("ml", "server")
)

reader_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("paddlepaddle-gpu==3.2.1", index_url="https://www.paddlepaddle.org.cn/packages/stable/cu126/",
                 extra_index_url="https://pypi.org/simple")
    .pip_install("paddleocr[doc-parser]>=3.6.0", "pdfplumber", "pypdfium2", "pypdf", "pillow-heif",
                 "opencv-python-headless")
    # PaddleX imports torch whenever it is installed, and a GPU torch clashes with Paddle's NCCL
    # (Day 4). This image needs no torch at all.
    .run_commands("pip uninstall -y torch torchvision torchaudio || true")
    .env({"PADDLE_PDX_CACHE_HOME": f"{MODELS}/paddlex", "HF_HOME": f"{MODELS}/hf",
          "PADDLE_PDX_MODEL_SOURCE": "huggingface"})
    .add_local_python_source("ml", "server")
)

api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("fastapi[standard]", "httpx", "python-multipart", "pillow", "pillow-heif", "numpy",
                 "pdfplumber", "pypdfium2", "pypdf", "opencv-python-headless")    # OpenCV: the user's own page
    .env({"HANDWRITING_PIPELINE": PIPELINE, "HANDWRITING_READER": READER})
    .add_local_python_source("ml", "server")
)


def _store():
    from server.jobs import JobStore
    return JobStore(jobs_dict)


def _saving_store():
    """For workers that make files: a job is "done" only when the API can see them."""
    store = _store()
    store.before_finish = data_vol.commit
    return store


@app.cls(image=writer_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=30 * 60,
         scaledown_window=GPU_IDLE_SECONDS, max_containers=MAX_WRITERS)
class Writer:
    @modal.enter()
    def load(self):
        import time
        t0 = time.time()
        try:
            self._load()
        finally:                                          # a crash loop at startup still counts toward the budget
            _store().add_gpu_seconds("writer", time.time() - t0, idle=False)   # cold start counts too

    def _load(self):
        import torch
        from transformers import AutoModel
        from ml.generate.eruku_fast import FastEruku

        self.torch = torch
        self.reader = None
        if PIPELINE == "new":                             # the same model, also asked how sure it is of a word
            from ml.handwriting.trace import WordReader
            self.reader = WordReader()
        else:
            self._load_old_reader()
        eruku = AutoModel.from_pretrained("blowing-up-groundhogs/eruku", trust_remote_code=True).to("cuda").eval()
        self.fe = FastEruku(eruku, fp16=False)            # Day 3: fp16 is slower on T4
        models_vol.commit()                               # keep downloaded weights for the next cold start

    def _load_old_reader(self):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.proc = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
        self.trocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to("cuda").eval()

    def read_line(self, img):
        with self.torch.inference_mode():
            pv = self.proc(images=img.convert("RGB"), return_tensors="pt").pixel_values.to("cuda")
            ids = self.trocr.generate(pv, max_new_tokens=96)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @modal.method()
    def warm(self) -> bool:
        _store().add_gpu_seconds("writer", 0)            # the idle time a warm-up keeps the GPU on
        return True

    @modal.method()
    def build_profile(self, job_id: str, uid: str, page_paths: list[str], reading: str | None = None) -> None:
        """reading: the call in which PageReader reads the same photos, already running."""
        from server.worker import hand_job, profile_job
        data_vol.reload()
        if PIPELINE == "new":
            wait = (lambda: modal.FunctionCall.from_id(reading).get(timeout=READER_WAIT_SECONDS)) if reading else None
            hand_job(_saving_store(), job_id, uid, page_paths, Path(DATA), self.reader, self.fe, wait)
        else:
            profile_job(_saving_store(), job_id, uid, page_paths, Path(DATA), self.read_line, self.fe)
        data_vol.commit()

    @modal.method()
    def write_pdf(self, job_id: str, uid: str, text: str, template: str, sample: str | None = None) -> None:
        from server.worker import generate_job, write_job
        data_vol.reload()
        if PIPELINE == "new":
            write_job(_saving_store(), job_id, uid, text, template, sample, Path(DATA), self.fe)
        else:
            generate_job(_saving_store(), job_id, uid, text, template, Path(DATA), self.read_line, self.fe)
        data_vol.commit()


@app.cls(image=page_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=10 * 60,
         scaledown_window=READER_IDLE_SECONDS, max_containers=MAX_READERS)
class PageReader:
    @modal.enter()
    def load(self):
        import time
        t0 = time.time()
        try:
            from ml.handwriting.read_page import PageReader as Qwen
            self.qwen = Qwen()
            models_vol.commit()
        finally:                                          # a crash loop at startup still counts toward the budget
            _store().add_gpu_seconds("page_reader", time.time() - t0, idle=False)

    @modal.method()
    def read(self, page_paths: list[str]) -> list[list[str]]:
        """The written lines of every photo."""
        import time
        from server.worker import open_image
        t0 = time.time()
        try:
            data_vol.reload()
            return [self.qwen.read(open_image(p)) for p in page_paths]
        finally:
            _store().add_gpu_seconds("page_reader", time.time() - t0 + READER_IDLE_SECONDS, idle=False)


@app.cls(image=reader_image, gpu="T4", volumes={DATA: data_vol, MODELS: models_vol}, timeout=15 * 60,
         scaledown_window=GPU_IDLE_SECONDS, max_containers=MAX_READERS)
class Reader:
    @modal.enter()
    def load(self):
        import time
        t0 = time.time()
        try:
            from ml.content.ocr_vl import load_pipeline
            self.pipe = load_pipeline()
            models_vol.commit()
        finally:                                          # a crash loop at startup still counts toward the budget
            _store().add_gpu_seconds("reader", time.time() - t0, idle=False)   # cold start counts too

    @modal.method()
    def ocr(self, job_id: str, path: str) -> None:
        from server.worker import ocr_job
        data_vol.reload()
        ocr_job(_store(), job_id, path, self.pipe)


@app.function(image=api_image, timeout=300)
def wait_for_choice(job_id: str, uid: str, text: str, template: str) -> None:
    """The seconds a user has to choose a writing sample pass here, not on a GPU."""
    from server.worker import choose_job
    choose_job(_store(), job_id, lambda sample: Writer().write_pdf.spawn(job_id, uid, text, template, sample).object_id)


class ModalBackend:
    data = Path(DATA)

    def before_read(self):
        try:
            data_vol.reload()
        except Exception:                 # a file is open in another request of this container: fine
            pass

    def after_write(self):
        data_vol.commit()

    def spawn(self, kind: str, job_id: str, uid: str, **kw) -> str:
        if kind == "profile":
            reading = None
            if PIPELINE == "new" and READER == "qwen":    # starts now, so that it is ready when the Writer needs it
                try:
                    reading = PageReader().read.spawn(kw["page_paths"]).object_id
                except Exception as e:                    # the Writer can do without
                    print(f"PageReader did not start: {e}")
            call = Writer().build_profile.spawn(job_id, uid, kw["page_paths"], reading)
        elif kind == "generate":
            call = Writer().write_pdf.spawn(job_id, uid, kw["text"], kw["template"])
        elif kind == "choose":
            call = wait_for_choice.spawn(job_id, uid, kw["text"], kw["template"])
        elif kind == "ocr":
            call = Reader().ocr.spawn(job_id, kw["path"])
        elif kind == "warm":
            call = Writer().warm.spawn()
        else:
            raise ValueError(kind)
        return call.object_id

    def cancel(self, call_id: str) -> None:
        modal.FunctionCall.from_id(call_id).cancel()

    def call_state(self, call_id: str) -> tuple[str, str]:
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=0)
            return "finished", ""
        except TimeoutError:
            return "running", ""
        except Exception as e:
            return "failed", str(e)


@app.function(image=api_image, volumes={DATA: data_vol}, secrets=secrets, timeout=120, scaledown_window=60)
@modal.concurrent(max_inputs=40)
@modal.asgi_app(label="handwriting-api")
def api():
    from server.api import create_app
    return create_app(ModalBackend(), _store())
