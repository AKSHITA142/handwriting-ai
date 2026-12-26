"""Local test of the website's backend with the new pipeline and fake GPU workers (no Modal, no GPU, no files kept).

    .venv/bin/python tools/test_api_new.py

The real job code runs; only Eruku and the reading model are faked. The old pipeline: tools/test_api_local.py.
"""
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update(DEV_KEY="testkey-local-0123456789abcd", HANDWRITING_PIPELINE="new")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from ml.handwriting.ballpoint import INK  # noqa: E402
from ml.handwriting.document import eruku_lines, make_document, parts_of  # noqa: E402
from ml.handwriting.lines import text_lines  # noqa: E402
from ml.layout.compose import TEMPLATES, Template, _blank_page  # noqa: E402
from ml.own_page import place  # noqa: E402
from ml.own_page.saved import load_page  # noqa: E402
from ml.own_page.scan import H as H_PAGE, W  # noqa: E402
from server import limits, worker  # noqa: E402
from server.api import create_app  # noqa: E402
from server.jobs import JobStore  # noqa: E402
from tools.fakes import FakeBackend, notebook_photo  # noqa: E402
from tools.test_own_page import LINES, sheet, shot  # noqa: E402
from tools.test_pipeline import FAILED, TEXT, check, drawn  # noqa: E402

NOTES = ("# Photosynthesis\nPlants make their own food using sunlight and water every single day.\n- water\n"
         "- carbon dioxide from the air around the leaves, which enters through very small holes\n"
         "1. The leaf takes in light.\n2. Sugar is made.\n\nConclusion\n\nAll life depends on it - really.")


def test_document():
    parts = parts_of(NOTES)
    kinds = ["heading" if p.how.heading else "bullet" if p.how.marker else "text" for p in parts]
    check("headings, bullets and text are told apart",
          kinds == ["heading", "text", "bullet", "bullet", "bullet", "bullet", "heading", "text"], str(kinds))
    lines = eruku_lines(parts)
    check("no lone short line goes to Eruku", all(len(t) >= 15 for t in lines), str(lines))
    check("every word goes to Eruku once", " ".join(lines).split() == [w for p in parts for w in p.words])
    check("plain paragraphs are written exactly as before", eruku_lines(parts_of(TEXT)) == [t for p in text_lines(TEXT) for t in p])
    check("a one-word text works", eruku_lines(parts_of("Hello")) == ["Hello"])
    check("an empty text gives nothing", eruku_lines(parts_of(" \n#\n\n- ")) == [])
    pages, rows = make_document([drawn(t).convert("L") for t in lines], parts)
    want = NOTES.replace("# ", "").split()
    check("the page says the whole text, with its bullets", " ".join(rows).split() == want, str(rows))
    check("every part starts on its own line", sum(r != "" for r in rows) >= len(parts) and rows[0] == "Photosynthesis")
    a = (abs(np.array(pages[0]).astype(int) - INK).max(2) < 40)
    first = np.flatnonzero(a[240:350].any(0))
    check("a heading is in the middle", abs((first[0] + first[-1]) / 2 - (162 + 1215)) < 60, f"{first[0]} {first[-1]}")

    words = "one two three four five six"
    glued = np.array(drawn(words).convert("L"))
    glued[40:43, 20:-40] = 40                                      # one stroke through the whole line: no gaps at all
    check("words that touch each other are still all there",
          make_document([Image.fromarray(glued)], parts_of(words + "."))[1] == [words + "."])

    paper = Image.new("RGB", (1240, 1754), (250, 240, 200))
    own = Template("custom", rule_gap=40, top=300, margin_x=200, right=62, rules=False, background=paper,
                   rows=list(range(300, 1500, 40)))
    many = parts_of("\n\n".join([TEXT] * 8))
    images = [drawn(t).convert("L") for t in eruku_lines(many)]
    for name, t in (("ruled", "ruled"), ("wide", "ruled_wide"), ("plain", "plain"), ("own page", own)):
        pages, rows = make_document(images, many, t)
        ink = [np.abs(np.array(p).astype(int) - INK).max(2) < 40 for p in pages]
        check(f"{name}: all words, more than one page, nothing over the edge",
              " ".join(rows).split() == [w for p in many for w in p.words] and len(pages) > 1
              and not any(i[:, -20:].any() for i in ink), f"{len(pages)} pages")
    check("own page: the photo is the paper", pages[0].getpixel((30, 30)) == (250, 240, 200))


def test_api(tmp: Path):
    limits.CHOOSE_SECONDS, limits.CHOOSE_GRACE = 3, 2                  # the real 45 s would make the test slow
    limits.DAILY.update(profile=99, generate=99)
    store = JobStore({})
    backend = FakeBackend(tmp, store)
    c = TestClient(create_app(backend, store))
    H, H2 = ({"Authorization": f"Bearer testkey-local-0123456789abcd:{n}"} for n in ("alice", "bob"))

    def status(job, h=H):
        return c.get(f"/jobs/{job['id']}", headers=h).json()

    def wait(job, until=("done", "failed")):
        for _ in range(600):
            j = status(job)
            if j["status"] in until:
                return j
            time.sleep(.05)
        raise RuntimeError(f"job did not finish: {j}")

    def photo(img, name="p.jpg"):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=92)
        return ("pages", (name, buf.getvalue(), "image/jpeg"))

    def generate(text=NOTES, template="ruled"):
        r = c.post("/generate", headers=H, json={"text": text, "template": template})
        return r.json() if r.status_code == 200 else {"error": r.text, "code": r.status_code}

    def learn(n=2):
        r = c.post("/me/profile", headers=H, files=[photo(notebook_photo()) for _ in range(n)])
        return wait(r.json())

    check("write before learning is refused", generate().get("code") == 400)
    j = wait(c.post("/me/profile", headers=H, files=[photo(Image.new("RGB", (900, 1200), "white"))]).json())
    check("a photo without writing: a clear message", j["status"] == "failed" and "handwriting" in j["error"], j["error"])
    j = learn()
    check("samples are made", j["status"] == "done" and [s["name"] for s in j["result"]["samples"]] == list("ABCD"), str(j))
    me = c.get("/me", headers=H).json()["profile"]
    check("nothing chosen yet, one recommended", me["pick"] is None and me["recommended"] in "ABCD")
    r = c.get(me["samples"][1]["url"], headers=H)
    check("a sample is a picture", r.status_code == 200 and r.content[:4] == b"\x89PNG")
    check("others cannot see it", c.get(me["samples"][1]["url"], headers=H2).status_code == 404)
    check("an unknown sample -> 404", c.get("/me/profile/samples/Z.png", headers=H).status_code == 404)
    check("the sample line shown is the recommended one", c.get("/me/profile/sample.png", headers=H).content
          == c.get(f"/me/profile/samples/{me['recommended']}.png", headers=H).content)

    # the user clicks
    job = generate()
    check("writing waits for the choice", job["status"] == "choosing" and job["seconds_left"] == 3, str(job))
    check("no GPU works during the wait", f"{job['id']}-w" not in backend.calls)
    check("only my own job", c.post(f"/jobs/{job['id']}/choose", headers=H2, json={"sample": "C"}).status_code == 404)
    check("only a real sample", c.post(f"/jobs/{job['id']}/choose", headers=H, json={"sample": "Z"}).status_code == 404)
    t0 = time.time()
    check("click", c.post(f"/jobs/{job['id']}/choose", headers=H, json={"sample": "C"}).status_code == 200)
    j = wait(job, ("queued", "running", "done"))
    check("writing starts at once", time.time() - t0 < 1.5, f"{time.time() - t0:.1f}")
    j = wait(job)
    check("written with the clicked sample", j["status"] == "done" and j["result"]["sample"] == "C", str(j))
    check("PDF", c.get(f"/jobs/{job['id']}/pdf", headers=H).content[:4] == b"%PDF")
    me = c.get("/me", headers=H).json()["profile"]
    check("the choice is remembered", (me["pick"], me["picked_by"]) == ("C", "user"))
    job = generate()
    check("not asked again", job["status"] != "choosing")
    check("a late click is refused", c.post(f"/jobs/{job['id']}/choose", headers=H, json={"sample": "A"}).status_code == 409)
    check("no change while writing", c.post("/me/profile/pick", headers=H, json={"sample": "A"}).status_code == 409)
    check("same sample again", wait(job)["result"]["sample"] == "C")
    check("changed later", c.post("/me/profile/pick", headers=H, json={"sample": "A"}).status_code == 200)
    check("the new one is used", wait(generate())["result"]["sample"] == "A")

    # nobody clicks, samples on the screen; then page closed
    for seen, least, most in ((True, 4, 5.8), (False, 5, 7.5)):
        learn(1)
        check("new handwriting: asked again", c.get("/me", headers=H).json()["profile"]["pick"] is None)
        job, t0 = generate(), time.time()
        if seen:
            time.sleep(1.5)                                            # the pictures take a while to load
            c.post(f"/jobs/{job['id']}/seen", headers=H)
            c.post(f"/jobs/{job['id']}/seen", headers=H)
            check("the countdown starts when they are seen", status(job)["seconds_left"] > 2.5)
        while store.get(job["id"])["status"] == "choosing" and time.time() - t0 < 20:
            time.sleep(.05)                                            # nobody asks the API: the server does it alone
        took = time.time() - t0
        check(f"seen={seen}: goes on by itself in time", least <= took <= most, f"{took:.1f} s")
        j, me = wait(job), c.get("/me", headers=H).json()["profile"]
        check(f"seen={seen}: with the recommended one, and it is saved",
              j["result"]["sample"] == me["recommended"] == me["pick"] and me["picked_by"] == "timer", str(j))

    # what Qwen3-VL read
    def says():
        job = learn(1)
        hand = json.loads((tmp / "users/dev-alice/profiles" / job["id"] / "hand.json").read_text())
        return job["status"], " ".join(s["says"] for s in hand["samples"].values())

    backend.read_pages = lambda: [["The quick, brown fox jumps over!"] * 20]
    check("Qwen's words are used", says()[1].count("quick, brown") >= 2 and "quick brown" not in says()[1])
    backend.read_pages = lambda: [["Something else is written here"]]
    check("words that do not fit are not used", says()[0] == "done" and "Something" not in says()[1])

    def late():
        raise TimeoutError("too late")

    backend.read_pages = late
    check("Qwen fails: samples with TrOCR's words", says()[0] == "done" and "quick brown" in says()[1])
    backend.read_pages = None

    # own notebook page and long text
    buf = io.BytesIO()
    _blank_page(TEMPLATES["ruled"]).save(buf, "JPEG", quality=95)
    page = c.post("/me/pages", headers=H, files={"file": ("mine.jpg", buf.getvalue(), "image/jpeg")}).json()
    check("own page", wait(generate(template=page["template"]))["status"] == "done", str(page))
    r = c.post("/me/pages", headers=H, files={"file": photo(shot(sheet(), [[330, 110], [1200, 260], [980, 1600], [80, 1430]]))[1]})
    page = r.json()
    check("a crooked photo of a page: straightened, all lines", r.status_code == 200 and page["lines"] == len(LINES)
          and "margin" in page["note"], r.text)
    folder = tmp / "users/dev-alice/pages" / page["id"]
    scanned = load_page(folder)
    check("the page is kept as it was found", scanned.image.size == (W, H_PAGE) and scanned.margin and len(scanned.rows) == len(LINES))
    used = []
    real, place.write_on = place.write_on, lambda *a: used.append(a[0]) or real(*a)
    j = wait(generate(template=page["template"]))
    check("written on the straight page, by its own rules", j["status"] == "done" and len(used) == 1
          and used[0].rows == scanned.rows, str(j))
    meta = json.loads((folder / "page.json").read_text())
    del meta["scan"]
    (folder / "page.json").write_text(json.dumps(meta))             # like a page saved before there was a scan
    check("a page saved earlier still works", wait(generate(template=page["template"]))["status"] == "done" and len(used) == 1)
    place.write_on = real
    r = c.post("/me/pages", headers=H, files={"file": photo(Image.new("RGB", (1600, 700), (240, 240, 240)))[1]})
    check("not a page: a clear message", r.status_code == 400 and "whole page" in r.json()["detail"], r.text)
    check("no photo stays in the uploads", not list((tmp / "users/dev-alice/uploads").glob("page_*")))
    job, seen = generate("\n\n".join([TEXT] * 20)), set()
    while (j := status(job))["status"] not in ("done", "failed"):
        seen.add(j["progress"])
        time.sleep(.02)
    check("long text: several pages, with progress", j["status"] == "done" and j["result"]["pages"] > 2 and len(seen) > 2, f"{j} {seen}")

    learn(1)

    def crash(job_id):
        raise RuntimeError("crash")

    store.chosen = crash
    job = generate()
    check("a crash while waiting does not leave the user stuck", wait(job)["status"] == "failed" and store.active("dev-alice") is None)


def test_saved_before_done():
    store, seen = JobStore({}), []
    job = store.create("u", "profile")
    store.before_finish = lambda: seen.append(store.get(job["id"])["status"])
    store.finish(job["id"], {})
    check("files are saved before the job says done", seen == ["queued"] and store.get(job["id"])["status"] == "done")

    def full():
        raise OSError("disk full")

    job = store.create("u", "profile")
    store.before_finish = full
    worker._run(store, job["id"], lambda: ({}, "ok"), "writer")
    check("files that cannot be saved: the job fails, not \"done\"", store.get(job["id"])["status"] == "failed")


if __name__ == "__main__":
    test_saved_before_done()
    test_document()
    with tempfile.TemporaryDirectory() as tmp:
        test_api(Path(tmp))
    print(f"\n{len(FAILED)} failed: {FAILED}" if FAILED else "\nall passed")
    sys.exit(bool(FAILED))
