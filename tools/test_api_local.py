"""Local end-to-end test of the API with fake GPU workers (no Modal, no GPU).

    python tools/test_api_local.py <dir with handwriting line crops> <a digital PDF> <work dir>

The real job code (server/worker.py -> ml/...) runs; only Eruku, TrOCR and PaddleOCR are faked.
"""
import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
os.environ["DEV_KEY"] = "testkey-local-0123456789abcd"
os.environ["HANDWRITING_PIPELINE"] = "old"        # the new one: tools/test_api_new.py
os.environ["ALLOWED_ORIGINS"] = "http://localhost:3000"

from fastapi.testclient import TestClient
from PIL import Image

from tools.fakes import FakeBackend

from server.api import create_app
from server.jobs import JobStore

LINES_DIR, PDF, WORK = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
WORK.mkdir(parents=True, exist_ok=True)


def make_pages(n=3):
    """Synthetic notebook pages made from real handwriting line crops."""
    crops = [Image.open(p).convert("L") for p in sorted(LINES_DIR.glob("*.png"))]
    pages = []
    for k in range(n):
        page = Image.new("L", (1700, 2200), 250)
        y = 150
        for c in (crops * 3)[k:k + 10]:
            c = c.resize((min(1400, int(c.width * 80 / c.height)), 80))
            page.paste(c, (150, y)); y += 190
        buf = io.BytesIO(); page.convert("RGB").save(buf, "JPEG", quality=90)
        pages.append(("pages", (f"page{k + 1}.jpg", buf.getvalue(), "image/jpeg")))
    return pages


store = JobStore({})
backend = FakeBackend(WORK, store)
c = TestClient(create_app(backend, store))
H = {"Authorization": "Bearer testkey-local-0123456789abcd:alice"}
H2 = {"Authorization": "Bearer testkey-local-0123456789abcd:bob"}


def wait(job, h=H):
    for _ in range(600):
        j = c.get(f"/jobs/{job['id']}", headers=h).json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.1)
    raise RuntimeError("job did not finish")


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({extra})" if extra else ""))
    if not cond:
        check.failed += 1
check.failed = 0

r = c.get("/health"); check("health", r.status_code == 200)
check("no token -> 401", c.get("/me").status_code == 401)
check("bad token -> 401", c.get("/me", headers={"Authorization": "Bearer nope"}).status_code == 401)
check("generate before profile -> 400", c.post("/generate", headers=H, json={"text": "hi"}).status_code == 400)
check("1 page only -> 400", c.post("/me/profile", headers=H, files=make_pages(1)).status_code == 400)
check("non-image page -> 400", c.post("/me/profile", headers=H,
      files=[("pages", ("a.txt", b"x", "text/plain")), ("pages", ("b.txt", b"y", "text/plain"))]).status_code == 400)

r = c.post("/me/profile", headers=H, files=make_pages(3)); check("profile upload -> job", r.status_code == 200, r.text[:200])
j = wait(r.json()); check("profile job done", j["status"] == "done", j.get("error") or j["result"])
me = c.get("/me", headers=H).json(); check("/me has profile", me["profile"] is not None, me["profile"])
r = c.get("/me/profile/sample.png", headers=H); check("sample.png", r.status_code == 200 and r.content[:4] == b"\x89PNG")
check("other user has no sample", c.get("/me/profile/sample.png", headers=H2).status_code == 404)

r = c.post("/extract", headers=H, data={"text": "# Title\nSome pasted text\nwith a break.\n\n- a bullet"})
check("extract text -> instant", r.json().get("status") == "done", r.json()["result"]["text"][:60].replace("\n", " | "))
r = c.post("/extract", headers=H, files={"file": ("ch.pdf", open(PDF, "rb").read(), "application/pdf")})
check("extract digital pdf -> instant", r.json().get("status") == "done",
      f"{r.json()['result']['source']}, skipped {r.json()['result']['skipped']}")
buf = io.BytesIO(); Image.new("RGB", (800, 600), "white").save(buf, "PNG")
r = c.post("/extract", headers=H, files={"file": ("photo.png", buf.getvalue(), "image/png")})
check("extract photo -> OCR job", r.status_code == 200 and "id" in r.json(), r.text[:120])
j = wait(r.json()); check("OCR job done", j["status"] == "done" and "Photo Notes" in j["result"]["text"], j["result"])
check("extract nothing -> 400", c.post("/extract", headers=H).status_code == 400)
check("extract .exe -> 400", c.post("/extract", headers=H, files={"file": ("x.exe", b"MZ", "x")}).status_code == 400)

text = "# Photosynthesis\n\nPlants make their own food using sunlight. " * 3 + "\n\n- water\n- carbon dioxide"
check("unknown template -> 400", c.post("/generate", headers=H, json={"text": text, "template": "x"}).status_code == 400)
check("too long -> 400", c.post("/generate", headers=H, json={"text": "a " * 7000}).status_code == 400)
r = c.post("/generate", headers=H, json={"text": text, "template": "ruled"}); check("generate -> job", r.status_code == 200, r.text[:120])
jid = r.json()["id"]
r2 = c.post("/generate", headers=H, json={"text": text})
check("second job while running -> 409 (or first already done)", r2.status_code in (409, 200), r2.status_code)
if r2.status_code == 200:
    wait(r2.json())
seen = set()
for _ in range(600):
    jj = c.get(f"/jobs/{jid}", headers=H).json(); seen.add(round(jj["progress"], 1))
    if jj["status"] in ("done", "failed"):
        break
    time.sleep(0.02)
check("generate job done", jj["status"] == "done", jj.get("error") or jj["result"])
check("progress reported", len(seen) >= 2, sorted(seen))
r = c.get(f"/jobs/{jid}/pdf", headers=H); check("pdf download", r.status_code == 200 and r.content[:4] == b"%PDF", f"{len(r.content)} bytes")
check("other user cannot see job", c.get(f"/jobs/{jid}", headers=H2).status_code == 404)
check("other user cannot get pdf", c.get(f"/jobs/{jid}/pdf", headers=H2).status_code == 404)
check("bad job id -> 404", c.get("/jobs/../../etc", headers=H).status_code == 404)
check("warmup", c.post("/warmup", headers=H).status_code == 200)

# the user's own blank notebook page
from ml.layout.compose import TEMPLATES as _T, _blank_page
def page_photo(kind="ruled", size=(1500, 2121)):
    im = _blank_page(_T[kind]).rotate(1.2, fillcolor=(250, 250, 245)).resize(size)
    bg = Image.new("RGB", (size[0] + 240, size[1] + 200), (70, 55, 45)); bg.paste(im, (120, 100))
    buf = io.BytesIO(); bg.save(buf, "JPEG", quality=90); return buf.getvalue()
r = c.post("/me/pages", headers=H, files={"file": ("blank.jpg", page_photo(), "image/jpeg")})
check("own ruled page: lines found", r.status_code == 200 and r.json()["ruled"] and r.json()["lines"] >= 25, r.json())
page = r.json()
r = c.post("/me/pages", headers=H, files={"file": ("plain.jpg", page_photo("plain"), "image/jpeg")})
check("own plain page: written as plain paper", r.status_code == 200 and not r.json()["ruled"], r.json())
r = c.post("/me/pages", headers=H, files={"file": ("strip.jpg", page_photo(size=(1500, 500)), "image/jpeg")})
check("a strip that is not page-shaped is refused", r.status_code == 400 and "whole page" in r.json()["detail"], r.json())
check("page list", [p["id"] for p in c.get("/me/pages", headers=H).json()["pages"]][-1] == page["id"])
check("thumbnail", c.get(page["thumb_url"], headers=H).headers["content-type"] == "image/jpeg")
check("other user cannot see my page", c.get(page["thumb_url"], headers=H2).status_code == 404)
r = c.post("/generate", headers=H, json={"text": text, "template": page["template"]})
jj = wait(r.json()) if r.status_code == 200 else {"status": r.status_code, "error": r.text}
check("generate on my own page", jj["status"] == "done", jj.get("error") or jj["result"])
check("generate with someone else's page id -> 400",
      c.post("/generate", headers=H2, json={"text": text, "template": page["template"]}).status_code == 400)
check("delete page", c.delete(f"/me/pages/{page['id']}", headers=H).json()["ok"] is True)
check("deleted page cannot be used", c.post("/generate", headers=H, json={"text": text, "template": page["template"]}).status_code == 400)

# monthly GPU budget: every finished job was charged
spent = store.spend_this_month()
check("GPU time is being charged", spent > 0, f"${spent:.4f} so far (fake jobs: mostly the 2-min idle charge)")
check("/me says GPU available", c.get("/me", headers=H2).json()["gpu_available"] is True)
from server import alerts, limits
sent = []
alerts.send_resend = lambda subject, body: sent.append(subject)      # no real emails in tests
key = [k for k in store.s if k.startswith("spend:") and k.endswith(":writer")][0]
saved = store.s[key]
for k in [k for k in store.s if k.startswith("alert:")]:
    del store.s[k]
store.s[key] = limits.MONTHLY_GPU_BUDGET_USD * 0.55
c.get("/me", headers=H); c.get("/me", headers=H)
check("owner emailed once at 50%", len(sent) == 1 and "50%" in sent[0], sent)
store.s[key] = limits.MONTHLY_GPU_BUDGET_USD * 0.85
c.get("/me", headers=H)
check("owner emailed at 80%", len(sent) == 2 and "80%" in sent[1], sent)
store.s[key] = limits.MONTHLY_GPU_BUDGET_USD
r = c.post("/generate", headers=H, json={"text": text})
check("owner emailed when cap reached", len(sent) == 3 and "reached" in sent[2], sent)
check("over monthly budget -> 503, neutral message",
      r.status_code == 503 and "busy" in r.json()["detail"] and "$" not in r.json()["detail"]
      and "free" not in r.json()["detail"].lower(), r.json())
c.get("/me", headers=H)
check("no repeat emails", len(sent) == 3, sent)
def _boom(subject, body): raise RuntimeError("resend down")
for k in [k for k in store.s if k.startswith("alert:")]:
    del store.s[k]
alerts.send_resend = _boom
check("email failure never breaks the API", c.get("/me", headers=H).status_code == 200)
alerts.send_resend = lambda subject, body: sent.append(subject)
c.get("/me", headers=H)
check("failed email is retried later", len(sent) == 4 and "reached" in sent[3], sent)
check("over budget: profile upload refused too", c.post("/me/profile", headers=H2, files=make_pages(2)).status_code == 503)
check("over budget: /me says GPU unavailable", c.get("/me", headers=H2).json()["gpu_available"] is False)
check("over budget: warmup does not start a GPU", c.post("/warmup", headers=H).json()["ok"] is False)
check("over budget: pasted text still works (no GPU)",
      c.post("/extract", headers=H, data={"text": "still free"}).json().get("status") == "done")
store.s[key] = saved

# a job whose GPU worker never starts (e.g. crash loop at startup) is given up on and its call cancelled
stuck = store.create("dev-alice", "generate", call_id="fc-stuck000000000")
store.set_active("dev-alice", stuck["id"])
store.s[f"job:{stuck['id']}"] = {**store.get(stuck["id"]), "updated": time.time() - limits.JOB_STALE_SECONDS - 1}
r = c.get(f"/jobs/{stuck['id']}", headers=H).json()
check("stuck job fails and its GPU call is cancelled",
      r["status"] == "failed" and "fc-stuck000000000" in backend.cancelled, (r["status"], backend.cancelled))
check("user can start again after a stuck job", store.active("dev-alice") is None)

# daily limit
store.s[[k for k in store.s if k.startswith("usage:dev-alice:") and k.endswith(":generate")][0]] = 15
check("daily limit -> 429", c.post("/generate", headers=H, json={"text": text}).status_code == 429)
r = c.options("/me", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
check("CORS allows the app origin", r.headers.get("access-control-allow-origin") == "http://localhost:3000")
r = c.options("/me", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
check("CORS blocks other origins", r.headers.get("access-control-allow-origin") is None)
print("\nALL PASSED" if not check.failed else f"\n{check.failed} FAILED")
