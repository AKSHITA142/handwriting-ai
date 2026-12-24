"""Fake GPU workers shared by the local API test and the local dev server (no Modal, no GPU).
The real job code (server/worker.py -> ml/...) runs; only Eruku, TrOCR and PaddleOCR are faked."""
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ml.generate.eruku_fast import RawLine
from server import limits, worker

SLOW = 0.0          # seconds of fake GPU work per line; the dev server sets this so progress is visible


class FakeFE:
    """Stands in for FastEruku: draws the text in a font, 64 px tall."""
    font = ImageFont.load_default(size=40)

    def style_latents(self, img, sample=True, max_width=None):
        return None

    def generate(self, style, texts, max_new_tokens=None, style_text="", guidance=1.0):
        out = []
        for t in texts:
            im = Image.new("L", (max(40, 22 * len(t)), 64), 255)
            ImageDraw.Draw(im).text((4, 8), t, fill=0, font=self.font)
            out.append(RawLine(im.convert("RGB"), True, 10))
            time.sleep(SLOW)
        return out


class FakeReader:
    """Stands in for WordReader. Every photo line "says" the same; darker words are surer."""
    def read(self, img):
        return "The quick brown fox jumps over"

    def surprise(self, images, texts, batch=24):
        return [1.0] * len(images)


def fake_read(img):
    return "The quick brown fox jumps over"


def notebook_photo(lines=8):
    """A drawn photo of a ruled page with blue writing."""
    page = Image.new("RGB", (1200, 100 * lines + 40), (214, 212, 226))
    d = ImageDraw.Draw(page)
    for k in range(lines):
        d.line([(0, 100 * k + 88), (1200, 100 * k + 88)], fill=(150, 148, 158), width=2)
        d.text((60, 100 * k + 30), "The quick brown fox jumps over the lazy", fill=(50, 60, 165),
               font=ImageFont.load_default(size=52))
    return page


class FakeOCR:
    def predict(self, x):
        class R:
            json = {"res": {"parsing_res_list": [
                {"block_label": "doc_title", "block_content": "Photo Notes"},
                {"block_label": "text", "block_content": "Read from a photo by the fake OCR."}]}}
        return [R()]


class FakeBackend:
    """Runs jobs in a thread, like a GPU container would."""
    def __init__(self, data, store):
        self.data, self.store, self.calls, self.cancelled = Path(data), store, {}, []

    read_pages = None                        # what Qwen3-VL would give: a function -> the lines of every photo

    def before_read(self): pass
    def after_write(self): pass

    def spawn(self, kind, job_id, uid, **kw):
        fe, new = FakeFE(), limits.PIPELINE == "new"

        def write(sample=None):
            self.wrote_with = sample
            worker.write_job(self.store, job_id, uid, kw["text"], kw["template"], sample, self.data, fe)

        def write_later(sample):
            t = threading.Thread(target=write, args=(sample,)); t.start()
            self.calls[f"{job_id}-w"] = t
            return f"fc-{job_id}-w"

        target = {
            "choose": lambda: worker.choose_job(self.store, job_id, write_later),
            "profile": (lambda: worker.hand_job(self.store, job_id, uid, kw["page_paths"], self.data, FakeReader(), fe,
                                                self.read_pages))
            if new else lambda: worker.profile_job(self.store, job_id, uid, kw["page_paths"], self.data, fake_read, fe),
            "generate": write if new else lambda: worker.generate_job(self.store, job_id, uid, kw["text"], kw["template"], self.data,
                                                    fake_read, fe),
            "ocr": lambda: worker.ocr_job(self.store, job_id, kw["path"], FakeOCR()),
            "warm": lambda: None,
        }[kind]
        t = threading.Thread(target=target); t.start()
        self.calls[job_id or "warm"] = t
        return f"fc-{job_id}"

    def cancel(self, call_id):
        self.cancelled.append(call_id)

    def call_state(self, call_id):
        t = self.calls.get(call_id[3:])
        return ("running", "") if t and t.is_alive() else ("finished", "")
