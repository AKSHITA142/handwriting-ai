"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, Extraction, Job, Me, postJson, saveBlob, waitForJob } from "@/lib/api";
import { TEMPLATE_NAMES } from "@/lib/config";
import Progress from "./Progress";

const MAX_UPLOAD_MB = 15;
const PHOTO_ACCEPT = "image/*,.heic,.heif";
const CONTENT_ACCEPT = ".pdf,.txt,.md,image/*,.heic,.heif";

function describeSkipped(skipped: Record<string, number>): string {
  const names: Record<string, string> = { table: "table", math: "maths formula", diagram: "diagram" };
  const parts = Object.entries(skipped).map(([k, n]) => `${n} ${names[k] || k}${n > 1 ? "s" : ""}`);
  return parts.length ? `Left out: ${parts.join(", ")} (support for these comes in a later version).` : "";
}

export default function Workspace({ token, email, onSignOut }: { token: string; email: string; onSignOut: () => void }) {
  const [me, setMe] = useState<Me | null>(null);
  const [loadError, setLoadError] = useState("");
  const [job, setJob] = useState<Job | null>(null);          // the one GPU job that may be running
  const [sampleUrl, setSampleUrl] = useState("");

  const [pages, setPages] = useState<File[]>([]);
  const [profileError, setProfileError] = useState("");

  const [text, setText] = useState("");
  const [extractInfo, setExtractInfo] = useState<string[]>([]);
  const [contentError, setContentError] = useState("");
  const [extracting, setExtracting] = useState(false);

  const [template, setTemplate] = useState("ruled");
  const [genError, setGenError] = useState("");
  const [pdfJob, setPdfJob] = useState<{ id: string; pages: number } | null>(null);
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
      setJob(start);
      const done = await waitForJob(token, start.id, setJob, () => unmounted.current);
      setJob(null);
      if (done.status === "failed") throw new ApiError(done.error || "The job failed. Please try again.", 500);
      return done;
    },
    [token],
  );

  async function finishJob(done: Job) {
    if (done.kind === "profile") {
      setPages([]);
      await loadMe();
    } else if (done.kind === "ocr") {
      applyExtraction(done.result as unknown as Extraction);
    } else if (done.kind === "generate") {
      setPdfJob({ id: done.id, pages: Number(done.result?.pages || 0) });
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
    // Start the GPU while the user is still preparing text, so "Generate" is quick. At most every 5 min.
    if (!me?.profile || !me.gpu_available || Date.now() - lastWarm.current < 5 * 60_000) return;
    lastWarm.current = Date.now();
    postJson(token, "/warmup", {}).catch(() => {});
  }

  function applyExtraction(ex: Extraction) {
    setText(ex.text);
    const info = [...(ex.notes || [])];
    const skipped = describeSkipped(ex.skipped || {});
    if (skipped) info.push(skipped);
    setExtractInfo(info);
    setPdfJob(null);
    warmUp();
  }

  // ---- step 1: handwriting -------------------------------------------------------------------
  function choosePages(list: FileList | null) {
    setProfileError("");
    const files = Array.from(list || []);
    const big = files.find((f) => f.size > MAX_UPLOAD_MB * 1024 * 1024);
    if (big) return setProfileError(`${big.name} is over ${MAX_UPLOAD_MB} MB. Use a smaller photo.`);
    // add to what is already chosen (phones often pick one photo at a time); skip exact repeats
    setPages((prev) => [...prev, ...files.filter((f) => !prev.some((p) => p.name === f.name && p.size === f.size))]);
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

  // ---- step 2: content -----------------------------------------------------------------------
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

  // ---- step 3: write -------------------------------------------------------------------------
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
      <div className="card">
        {loadError ? (
          <>
            <p className="error">{loadError}</p>
            <button onClick={loadMe}>Try again</button>
          </>
        ) : (
          <p className="muted">Loading…</p>
        )}
      </div>
    );
  }

  const busy = job !== null || extracting;
  const maxChars = me.limits.max_text_chars;
  const profile = me.profile;
  const [minPages, maxPages] = me.limits.profile_pages;

  return (
    <>
      <div className="account small muted">
        Signed in as {email}{" "}
        <button className="link" onClick={onSignOut}>
          Sign out
        </button>
      </div>

      {/* ---------------- 1. handwriting ---------------- */}
      <section className="card">
        <h2>
          <span className="step">1</span> Your handwriting
        </h2>
        {profile ? (
          <div className="profile">
            {sampleUrl && (
              // eslint-disable-next-line @next/next/no-img-element
              <img className="sample" src={sampleUrl} alt="A sample line written in your handwriting" />
            )}
            <p className="small muted">
              Learned from {profile.good_lines} clear lines on your pages.
            </p>
            {profile.warnings.map((w) => (
              <p key={w} className="warn small">
                {w}
              </p>
            ))}
          </div>
        ) : (
          <p className="muted">
            Upload {minPages}–{maxPages} photos of notebook pages you wrote by hand. Take them in good light, from straight
            above, with the whole page in the picture. Pages with numbers and many different letters work best.
          </p>
        )}
        <div className="row">
          <label className={`button ${busy ? "disabled" : ""}`}>
            {pages.length ? "Add more photos" : profile ? "Replace with new pages" : "Choose photos"}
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
        </div>
        {job?.kind === "profile" && <Progress job={job} />}
        {profileError && <p className="error">{profileError}</p>}
      </section>

      {/* ---------------- 2. content ---------------- */}
      <section className={`card ${profile ? "" : "dim"}`}>
        <h2>
          <span className="step">2</span> What should I write?
        </h2>
        <p className="muted small">
          Paste or type below, or upload a PDF, photo or screenshot and check the text before writing.
        </p>
        <textarea
          value={text}
          rows={12}
          placeholder={"# Heading\nA paragraph of notes...\n- a bullet point"}
          onChange={(e) => {
            setText(e.target.value);
            setPdfJob(null);
            if (e.target.value.length > 40) warmUp();
          }}
        />
        <div className="row between">
          <label className={`button ${busy ? "disabled" : ""}`}>
            {extracting ? "Reading file…" : "Upload a file"}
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
          <span className={`small ${text.length > maxChars ? "error" : "muted"}`}>
            {text.length.toLocaleString()} / {maxChars.toLocaleString()} characters
          </span>
        </div>
        {job?.kind === "ocr" && <Progress job={job} />}
        {extractInfo.map((n) => (
          <p key={n} className="info small">
            {n}
          </p>
        ))}
        {contentError && <p className="error">{contentError}</p>}
      </section>

      {/* ---------------- 3. write ---------------- */}
      <section className={`card ${profile && text.trim() ? "" : "dim"}`}>
        <h2>
          <span className="step">3</span> Write it in my handwriting
        </h2>
        <div className="templates">
          {me.limits.templates.map((t) => (
            <label key={t} className={`template ${template === t ? "on" : ""}`}>
              <input type="radio" name="template" value={t} checked={template === t} onChange={() => setTemplate(t)} />
              <span className={`swatch ${t}`} />
              {TEMPLATE_NAMES[t] || t}
            </label>
          ))}
        </div>
        <div className="row">
          <button
            className="primary"
            disabled={busy || !profile || !text.trim() || text.length > maxChars}
            onClick={generate}
          >
            Write my PDF
          </button>
          {pdfJob && (
            <button className="primary success" onClick={download} disabled={downloading}>
              {downloading ? "Downloading…" : `Download PDF${pdfJob.pages ? ` (${pdfJob.pages} page${pdfJob.pages > 1 ? "s" : ""})` : ""}`}
            </button>
          )}
        </div>
        {!profile && <p className="muted small">First teach it your handwriting in step 1.</p>}
        {job?.kind === "generate" && <Progress job={job} />}
        {genError && <p className="error">{genError}</p>}
      </section>
    </>
  );
}
