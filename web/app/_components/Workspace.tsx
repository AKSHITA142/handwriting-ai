"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, Extraction, Job, Me, postJson, saveBlob, waitForJob } from "@/lib/api";
import { TEMPLATE_NAMES } from "@/lib/config";
import PagePicker from "./PagePicker";
import Progress, { track, Tracked } from "./Progress";
import SamplePicker from "./SamplePicker";

const MAX_UPLOAD_MB = 15;
const PHOTO_ACCEPT = "image/*,.heic,.heif";
const CONTENT_ACCEPT = ".pdf,.txt,.md,image/*,.heic,.heif";
const SECONDS_PER_LINE = 1.9;          // measured on Modal T4 with the new pipeline (15 lines of 42 letters in 21 s)
const CHARS_PER_LINE = 55;

function describeSkipped(skipped: Record<string, number>): string {
  const names: Record<string, string> = { table: "table", math: "maths formula", diagram: "diagram" };
  const parts = Object.entries(skipped).map(([k, n]) => `${n} ${names[k] || k}${n > 1 ? "s" : ""}`);
  return parts.length ? `Left out: ${parts.join(", ")} (support for these comes in a later version).` : "";
}

function estimate(text: string): string {
  const lines = text
    .split("\n")
    .reduce((n, l) => n + Math.max(1, Math.ceil(l.trim().length / CHARS_PER_LINE)), 0);
  const sec = lines * SECONDS_PER_LINE + 8;
  const pages = Math.max(1, Math.ceil(lines / 28));
  const time = sec < 60 ? `about ${Math.max(10, Math.round(sec / 10) * 10)} seconds` : `about ${Math.round(sec / 60)} min`;
  return `≈ ${lines} lines on ${pages} page${pages > 1 ? "s" : ""} · ${time}`;
}

export default function Workspace({ token }: { token: string }) {
  const [me, setMe] = useState<Me | null>(null);
  const [loadError, setLoadError] = useState("");
  const [job, setJob] = useState<Tracked | null>(null);       // the one GPU job that may be running
  const [sampleUrl, setSampleUrl] = useState("");

  const [pages, setPages] = useState<File[]>([]);
  const [profileError, setProfileError] = useState("");
  const [replacing, setReplacing] = useState(false);
  const [changing, setChanging] = useState(false);            // choosing another writing sample
  const [clicked, setClicked] = useState("");                 // the sample just clicked, until the server knows

  const [tab, setTab] = useState<"type" | "upload">("type");
  const [text, setText] = useState("");
  const [extractInfo, setExtractInfo] = useState<string[]>([]);
  const [contentError, setContentError] = useState("");
  const [extracting, setExtracting] = useState(false);
  const [drag, setDrag] = useState(false);

  const [template, setTemplate] = useState("ruled");
  const [genError, setGenError] = useState("");
  const [pdfJob, setPdfJob] = useState<{ id: string; pages: number; seconds: number; sample: string } | null>(null);
  const [downloading, setDownloading] = useState(false);

  const unmounted = useRef(false);
  const lastWarm = useRef(0);

  const loadMe = useCallback(async () => {
    try {
      const m = await api<Me>(token, "/me");
      setMe(m);
      setLoadError("");
      return m;
    } catch (e) {
      setLoadError((e as Error).message);
      return null;
    }
  }, [token]);

  // sample line in the user's handwriting (needs the auth header, so fetch it as a blob)
  useEffect(() => {
    if (!me?.profile) return;
    let url = "";
    api<Blob>(token, "/me/profile/sample.png")
      .then((b) => {
        url = URL.createObjectURL(b);
        setSampleUrl(url);
      })
      .catch(() => setSampleUrl(""));
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [me?.profile, token]);

  const runJob = useCallback(
    async (start: Job) => {
      setJob((prev) => track(prev, start));
      const done = await waitForJob(token, start.id, (j) => setJob((prev) => track(prev, j)), () => unmounted.current);
      setJob(null);
      if (done.status === "failed") throw new ApiError(done.error || "The job failed. Please try again.", 500);
      return done;
    },
    [token],
  );

  async function finishJob(done: Job) {
    if (done.kind === "profile") {
      setPages([]);
      setReplacing(false);
      setChanging(false);
      setPdfJob(null);
      await loadMe();
    } else if (done.kind === "ocr") {
      applyExtraction(done.result as unknown as Extraction);
    } else if (done.kind === "generate") {
      setPdfJob({
        id: done.id,
        pages: Number(done.result?.pages || 0),
        seconds: Number(done.result?.seconds || 0),
        sample: String(done.result?.sample || ""),
      });
      if (done.result?.sample) await loadMe();       // the sample is saved now, also when the time ran out
    }
  }
  const finishRef = useRef(finishJob);
  useEffect(() => {
    finishRef.current = finishJob;
  });

  // first load: profile + a job that was still running when the page was closed
  useEffect(() => {
    unmounted.current = false;
    api<Me>(token, "/me")
      .then((m) => {
        setMe(m);
        return m;
      })
      .catch((e) => {
        setLoadError((e as Error).message);
        return null;
      })
      .then((m) => {
        const active = m?.active_job;
        if (!active) return;
        const setErr = { profile: setProfileError, ocr: setContentError, generate: setGenError }[active.kind];
        runJob(active)
          .then((done) => finishRef.current(done))
          .catch((e) => e.status !== -1 && setErr((e as Error).message));
      });
    return () => {
      unmounted.current = true;
    };
  }, [token, runJob]);

  function warmUp() {
    // Start the GPU while the user is still preparing text, so "Write" is quick. At most every 5 min.
    if (!me?.profile || !me.gpu_available || Date.now() - lastWarm.current < 5 * 60_000) return;
    lastWarm.current = Date.now();
    postJson(token, "/warmup", {}).catch(() => {});
  }

  function applyExtraction(ex: Extraction) {
    setText(ex.text);
    setTab("type");
    const info = [...(ex.notes || [])];
    const skipped = describeSkipped(ex.skipped || {});
    if (skipped) info.push(skipped);
    info.unshift("Here is the text we found. Check it and fix anything before writing.");
    setExtractInfo(info);
    setPdfJob(null);
    warmUp();
  }

  // ---- 1. handwriting ------------------------------------------------------------------------
  function choosePages(list: FileList | null) {
    setProfileError("");
    const files = Array.from(list || []);
    const big = files.find((f) => f.size > MAX_UPLOAD_MB * 1024 * 1024);
    if (big) return setProfileError(`${big.name} is over ${MAX_UPLOAD_MB} MB. Use a smaller photo.`);
    // add to what is already chosen (phones often pick one photo at a time); skip exact repeats
    setPages((prev) => [...prev, ...files.filter((f) => !prev.some((p) => p.name === f.name && p.size === f.size))]);
  }

  async function changeSample(name: string) {
    setProfileError("");
    setClicked(name);
    try {
      await postJson(token, "/me/profile/pick", { sample: name });
      await loadMe();
      setChanging(false);
    } catch (e) {
      setProfileError((e as Error).message);
    } finally {
      setClicked("");
    }
  }

  async function uploadProfile() {
    if (!me) return;
    const [min, max] = me.limits.profile_pages;
    if (pages.length < min || pages.length > max) {
      return setProfileError(`Choose ${min} to ${max} photos of your handwriting.`);
    }
    setProfileError("");
    const form = new FormData();
    pages.forEach((f) => form.append("pages", f, f.name));
    try {
      const start = await api<Job>(token, "/me/profile", { method: "POST", body: form });
      await finishJob(await runJob(start));
    } catch (e) {
      if ((e as ApiError).status !== -1) setProfileError((e as Error).message);
    }
  }

  // ---- 2. content ----------------------------------------------------------------------------
  async function uploadContent(file: File | undefined) {
    if (!file) return;
    setContentError("");
    setExtractInfo([]);
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return setContentError(`Files must be under ${MAX_UPLOAD_MB} MB.`);
    const form = new FormData();
    form.append("file", file, file.name);
    setExtracting(true);
    try {
      const r = await api<{ status: string; result: Extraction } | Job>(token, "/extract", { method: "POST", body: form });
      if ("id" in r) {
        await finishJob(await runJob(r));        // photo / scanned PDF: read on the GPU
      } else {
        applyExtraction(r.result);                // text or digital PDF: instant
      }
    } catch (e) {
      if ((e as ApiError).status !== -1) setContentError((e as Error).message);
    } finally {
      setExtracting(false);
    }
  }

  // ---- 4. write ------------------------------------------------------------------------------
  const choosingId = job?.status === "choosing" ? job.id : "";

  const samplesShown = useCallback(() => {
    if (choosingId) postJson(token, `/jobs/${choosingId}/seen`, {}).catch(() => {});      // the server waits a little longer without it
  }, [token, choosingId]);

  async function chooseAndWrite(name: string) {
    setGenError("");
    setClicked(name);
    try {
      await postJson(token, `/jobs/${choosingId}/choose`, { sample: name });
      await loadMe();
    } catch (e) {
      setGenError((e as Error).message);
    } finally {
      setClicked("");
    }
  }

  async function generate() {
    setGenError("");
    setPdfJob(null);
    try {
      const start = await postJson<Job>(token, "/generate", { text, template });
      await finishJob(await runJob(start));
    } catch (e) {
      if ((e as ApiError).status !== -1) setGenError((e as Error).message);
    }
  }

  async function download() {
    if (!pdfJob) return;
    setDownloading(true);
    try {
      saveBlob(await api<Blob>(token, `/jobs/${pdfJob.id}/pdf`), "handwritten_notes.pdf");
    } catch (e) {
      setGenError((e as Error).message);
    } finally {
      setDownloading(false);
    }
  }

  if (!me) {
    return (
      <div className="wrap">
        <div className="card">
          {loadError ? (
            <>
              <p className="error">{loadError}</p>
              <button onClick={loadMe}>Try again</button>
            </>
          ) : (
            <p className="muted">Loading your desk…</p>
          )}
        </div>
      </div>
    );
  }

  const busy = job !== null || extracting;
  const maxChars = me.limits.max_text_chars;
  const profile = me.profile;
  const [minPages, maxPages] = me.limits.profile_pages;
  const pageName = template.startsWith("custom:") ? "your own page" : TEMPLATE_NAMES[template] || template;
  const showUploader = !profile || replacing;
  const samples = profile?.samples || [];
  const several = samples.length > 1;
  const choosing = job?.status === "choosing";
  const picking = several && !replacing && !choosing && (changing || !profile?.pick);
  const inUse = profile?.pick || profile?.recommended;

  return (
    <div className="wrap">
      {/* ---------------- 1. handwriting ---------------- */}
      <section className="card">
        <div className="card-head">
          <span className={`step ${profile ? "done" : ""}`}>{profile ? "✓" : "1"}</span>
          <h2>Your handwriting</h2>
          {profile && !replacing && (
            <button className="right" disabled={busy} onClick={() => setReplacing(true)}>
              {profile.samples ? "New handwriting" : "Replace"}
            </button>
          )}
        </div>
        {profile && picking && !(job?.kind === "generate") && (
          <>
            <p className="muted">
              We wrote the same two lines in {samples.length} ways, all copied from your handwriting. Which one looks
              most like yours?
            </p>
            <SamplePicker
              token={token}
              samples={samples}
              recommended={profile.recommended || ""}
              picked={clicked || profile.pick || null}
              disabled={busy || clicked !== ""}
              onPick={changeSample}
            />
            {changing && (
              <button className="link" style={{ alignSelf: "flex-start" }} onClick={() => setChanging(false)}>
                keep sample {profile.pick}
              </button>
            )}
          </>
        )}
        {profile && !picking && (
          <div className="row" style={{ alignItems: "flex-start" }}>
            {sampleUrl && (
              // eslint-disable-next-line @next/next/no-img-element
              <img className="sample" src={sampleUrl} alt="A sample line written in your handwriting" />
            )}
            <div className="chips">
              <span className="chip">{profile.good_lines} clear lines learned</span>
              {!profile.samples && <span className="chip">{profile.references} style samples</span>}
              {several && !choosing && (
                <>
                  <span className="chip">Sample {inUse} in use</span>
                  <button className="link small" disabled={busy} onClick={() => setChanging(true)}>
                    change
                  </button>
                </>
              )}
            </div>
          </div>
        )}
        {profile?.warnings.map((w) => (
          <p key={w} className="warn small">
            {w}
          </p>
        ))}
        {showUploader && (
          <>
            <p className="muted">
              {minPages === 1
                ? "Upload a clear photo of one handwritten paragraph (5–6 full lines). Write neatly in blue pen, and take the photo from straight above in good light."
                : `Upload ${minPages}–${maxPages} photos of notebook pages you wrote by hand: good light, from straight above, the whole page in the picture. Pages with numbers and many different letters work best.`}
            </p>
            <div className="row">
              <label className={`button ${busy ? "disabled" : ""}`}>
                {pages.length ? "➕ Add more photos" : "📷 Choose photos"}
                <input
                  type="file"
                  accept={PHOTO_ACCEPT}
                  multiple
                  hidden
                  disabled={busy}
                  onChange={(e) => {
                    choosePages(e.target.files);
                    e.target.value = "";
                  }}
                />
              </label>
              {pages.length > 0 && (
                <>
                  <span className="small">
                    {pages.length} photo{pages.length > 1 ? "s" : ""} chosen{" "}
                    <button className="link" disabled={busy} onClick={() => setPages([])}>
                      clear
                    </button>
                  </span>
                  <button className="primary" disabled={busy} onClick={uploadProfile}>
                    Learn my handwriting
                  </button>
                </>
              )}
              {replacing && (
                <button className="link" disabled={busy} onClick={() => setReplacing(false)}>
                  cancel
                </button>
              )}
            </div>
          </>
        )}
        {job?.kind === "profile" && <Progress job={job} />}
        {profileError && <p className="error">{profileError}</p>}
      </section>

      {/* ---------------- 2 + 3 side by side ---------------- */}
      <div className="duo">
        <section className={`card ${profile ? "" : "dim"}`}>
          <div className="card-head">
            <span className={`step ${text.trim() ? "done" : ""}`}>{text.trim() ? "✓" : "2"}</span>
            <h2>What should I write?</h2>
          </div>
          <div className="tabs" role="tablist">
            <button role="tab" aria-selected={tab === "type"} className={tab === "type" ? "on" : ""} onClick={() => setTab("type")}>
              ✏️ Type or paste
            </button>
            <button
              role="tab"
              aria-selected={tab === "upload"}
              className={tab === "upload" ? "on" : ""}
              onClick={() => setTab("upload")}
            >
              📎 Upload a file
            </button>
          </div>
          {tab === "type" ? (
            <>
              <textarea
                value={text}
                rows={12}
                aria-label="Text to write"
                placeholder={"# Photosynthesis\nPlants make their own food using sunlight...\n- Carbon dioxide from the air\n- Water from the soil"}
                onChange={(e) => {
                  setText(e.target.value);
                  setPdfJob(null);
                  if (e.target.value.length > 40) warmUp();
                }}
              />
              <div className="row between">
                <span className="muted small"># for a heading, - for a bullet point</span>
                <span className={`small ${text.length > maxChars ? "error" : "muted"}`}>
                  {text.length.toLocaleString()} / {maxChars.toLocaleString()}
                </span>
              </div>
            </>
          ) : (
            <label
              className={`dropzone ${drag ? "drag" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDrag(true);
              }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDrag(false);
                if (!busy) uploadContent(e.dataTransfer.files?.[0]);
              }}
            >
              <span className="big-icon" aria-hidden>
                {extracting ? "⏳" : "📄"}
              </span>
              <b>{extracting ? "Reading your file…" : "Drop a file here, or click to choose"}</b>
              <span className="muted small">PDF, photo of a page, screenshot or .txt · up to {MAX_UPLOAD_MB} MB</span>
              <input
                type="file"
                accept={CONTENT_ACCEPT}
                hidden
                disabled={busy}
                onChange={(e) => {
                  uploadContent(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
            </label>
          )}
          {job?.kind === "ocr" && <Progress job={job} />}
          {extractInfo.map((n) => (
            <p key={n} className="info small">
              {n}
            </p>
          ))}
          {contentError && <p className="error">{contentError}</p>}
        </section>

        <section className={`card ${profile ? "" : "dim"}`}>
          <div className="card-head">
            <span className="step done">3</span>
            <h2>Choose your page</h2>
          </div>
          <PagePicker
            token={token}
            templates={me.limits.templates}
            value={template}
            onChange={(t) => {
              setTemplate(t);
              setPdfJob(null);
            }}
            disabled={busy}
          />
        </section>
      </div>

      {/* ---------------- 4. write ---------------- */}
      <section className={`card ${profile && (text.trim() || pdfJob || job?.kind === "generate") ? "" : "dim"}`}>
        <div className="card-head">
          <span className={`step ${pdfJob ? "done" : ""}`}>{pdfJob ? "✓" : "4"}</span>
          <h2>Get your handwritten PDF</h2>
        </div>
        {choosing && profile ? (
          <SamplePicker
            token={token}
            samples={samples}
            recommended={profile.recommended || ""}
            picked={clicked || null}
            secondsLeft={job.seconds_left}
            disabled={clicked !== ""}
            onPick={chooseAndWrite}
            onShown={samplesShown}
          />
        ) : job?.kind === "generate" ? (
          <Progress job={job} />
        ) : pdfJob ? (
          <div className="result">
            <span style={{ fontSize: "1.8rem" }} aria-hidden>
              🎉
            </span>
            <span>
              <b>Your PDF is ready</b>
              <br />
              <span className="small muted">
                {pdfJob.pages} page{pdfJob.pages === 1 ? "" : "s"} on {pageName}
                {pdfJob.sample && several ? ` · sample ${pdfJob.sample}` : ""}
                {pdfJob.seconds ? ` · written in ${Math.round(pdfJob.seconds)} s` : ""}
              </span>
            </span>
            <button className="primary success big" style={{ marginLeft: "auto" }} onClick={download} disabled={downloading}>
              {downloading ? "Downloading…" : "⬇️ Download PDF"}
            </button>
          </div>
        ) : (
          <div className="row between">
            <span className="muted small">
              {!profile
                ? "First teach it your handwriting (step 1)."
                : !text.trim()
                  ? "Add some text in step 2."
                  : `${estimate(text)} on ${pageName}. Add up to a minute if the GPU is asleep.`}
            </span>
            <button
              className="primary big"
              disabled={busy || !profile || !text.trim() || text.length > maxChars}
              onClick={generate}
            >
              ✍️ Write my PDF
            </button>
          </div>
        )}
        {pdfJob && !job && (
          <button className="link small" style={{ alignSelf: "flex-start" }} onClick={generate} disabled={busy}>
            Write it again
          </button>
        )}
        {genError && <p className="error">{genError}</p>}
      </section>
    </div>
  );
}
