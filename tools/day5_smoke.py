"""Day 5: test the deployed API end to end, exactly like the app will use it.

    python tools/day5_smoke.py --url https://<you>--handwriting-api.modal.run --key <DEV_KEY> \
        --pages page1.jpg page2.jpg page3.jpg [--pdf notes.pdf] [--photo textbook.jpg]

Writes the sample line and the handwritten PDF to day5_out/ and prints timings (incl. cold starts).
"""
import argparse
import sys
import time
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--key", required=True, help="DEV_KEY from the Modal secret")
ap.add_argument("--pages", nargs="+", required=True, help="2-8 photos of your handwriting")
ap.add_argument("--pdf", help="a digital PDF to extract")
ap.add_argument("--photo", help="a photo/screenshot of printed text to OCR")
ap.add_argument("--user", default="smoke")
a = ap.parse_args()

OUT = Path("day5_out"); OUT.mkdir(exist_ok=True)
c = httpx.Client(base_url=a.url.rstrip("/"), headers={"Authorization": f"Bearer {a.key}:{a.user}"}, timeout=120)


def ok(r):
    if r.status_code >= 400:
        sys.exit(f"HTTP {r.status_code} {r.request.method} {r.request.url.path}: {r.text}")
    return r


def wait(job, label):
    t0, last = time.time(), None
    while True:
        j = ok(c.get(f"/jobs/{job['id']}")).json()
        line = f"  {label}: {j['status']:8s} {j['progress']:4.0%}  {j['message']}"
        if line != last:
            print(f"{line}  [{time.time() - t0:5.0f}s]"); last = line
        if j["status"] in ("done", "failed"):
            if j["status"] == "failed":
                sys.exit(f"{label} failed: {j['error']}")
            return j, time.time() - t0
        time.sleep(2)


t0 = time.time(); ok(c.get("/health")); print(f"health ok ({time.time() - t0:.1f}s; first call includes API cold start)")
print("me:", ok(c.get("/me")).json())

print("\n1) handwriting profile")
files = [("pages", (Path(p).name, open(p, "rb").read())) for p in a.pages]
j, secs = wait(ok(c.post("/me/profile", files=files)).json(), "profile")
print("  result:", j["result"], f"\n  took {secs:.0f}s (includes GPU cold start + model download on the very first run)")
(OUT / "sample.png").write_bytes(ok(c.get("/me/profile/sample.png")).content)
print("  saved day5_out/sample.png")

text = None
if a.pdf:
    print("\n2) extract digital PDF")
    r = ok(c.post("/extract", files={"file": (Path(a.pdf).name, open(a.pdf, "rb").read())})).json()
    res = r["result"] if r.get("status") == "done" else wait(r, "pdf ocr")[0]["result"]
    print(f"  {res['source']}, {res['pages']} pages, skipped {res['skipped']}, {res['seconds']}s")
    text = res["text"]
if a.photo:
    print("\n3) OCR a photo")
    j, secs = wait(ok(c.post("/extract", files={"file": (Path(a.photo).name, open(a.photo, "rb").read())})).json(), "ocr")
    print(f"  {secs:.0f}s (first run includes OCR GPU cold start + model download)\n  ---\n"
          + "\n".join("  " + l for l in j["result"]["text"].splitlines()[:12]) + "\n  ---")
    text = text or j["result"]["text"]

print("\n4) generate")
if not text:
    text = ("# Photosynthesis\n\nPhotosynthesis is the process by which green plants make their own food. "
            "It takes place in the chloroplasts of leaf cells, which contain the green pigment chlorophyll.\n\n"
            "- Carbon dioxide from the air\n- Water from the soil\n- Sunlight")
text = text[:1800]                              # about one page: keeps the test quick and cheap
ok(c.post("/warmup"))
j, secs = wait(ok(c.post("/generate", json={"text": text, "template": "ruled"})).json(), "generate")
print("  result:", j["result"])
(OUT / "handwritten.pdf").write_bytes(ok(c.get(j["result"]["pdf_url"])).content)
print(f"  saved day5_out/handwritten.pdf ({secs:.0f}s)")
print("\nALL STEPS OK")
