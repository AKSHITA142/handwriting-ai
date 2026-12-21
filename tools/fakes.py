"""Fake GPU workers shared by the local API test and the local dev server (no Modal, no GPU).
The real job code (server/worker.py -> ml/...) runs; only Eruku, TrOCR and PaddleOCR are faked."""
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ml.generate.eruku_fast import RawLine
from server import worker

SLOW = 0.0          # seconds of fake GPU work per line; the dev server sets this so progress is visible


class FakeFE:
    """Stands in for FastEruku: draws the text in a font, 64 px tall."""
    font = ImageFont.load_default(size=40)

    def style_latents(self, img, sample=True):
        return None

    def generate(self, style, texts, max_new_tokens=None):
        out = []
        for t in texts:
            im = Image.new("L", (max(40, 22 * len(t)), 64), 255)
            ImageDraw.Draw(im).text((4, 8), t, fill=0, font=self.font)
            out.append(RawLine(im.convert("RGB"), True, 10))
            time.sleep(SLOW)
        return out


def fake_read(img):
    return "The quick brown fox jumps over"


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

    def before_read(self): pass
    def after_write(self): pass

    def spawn(self, kind, job_id, uid, **kw):
        fe = FakeFE()
        target = {
            "profile": lambda: worker.profile_job(self.store, job_id, uid, kw["page_paths"], self.data, fake_read, fe),
            "generate": lambda: worker.generate_job(self.store, job_id, uid, kw["text"], kw["template"], self.data,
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
