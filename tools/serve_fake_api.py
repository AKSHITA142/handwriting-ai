"""Run the real API locally with fake GPU workers, for building and testing the website.

    python tools/serve_fake_api.py [port]

Then in web/.env.local:
    NEXT_PUBLIC_API_URL=http://127.0.0.1:8010
    NEXT_PUBLIC_DEV_TOKEN=localdev-0123456789abcdefgh:me
No Modal, no GPU, no money. "Handwriting" is drawn with a plain font; OCR returns a fixed text.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
os.environ.setdefault("DEV_KEY", "localdev-0123456789abcdefgh")
os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:3000")

import uvicorn

from server.api import create_app
from server.jobs import JobStore
from tools import fakes

if __name__ == "__main__":
    work = Path("/tmp/handwriting-fake-api")
    work.mkdir(parents=True, exist_ok=True)
    fakes.SLOW = 0.4                       # make progress visible in the browser
    store = JobStore({})
    app = create_app(fakes.FakeBackend(work, store), store)
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8010)
