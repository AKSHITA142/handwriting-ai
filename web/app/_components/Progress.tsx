"use client";

import { useEffect, useState } from "react";
import type { Job } from "@/lib/api";

/** A job plus what we need to estimate the time left: when it started running and at what %. */
export type Tracked = Job & { firstRun?: { t: number; p: number }; lastAt: number; startedAt: number };

export function track(prev: Tracked | null, job: Job): Tracked {
  const now = Date.now();
  // the time spent choosing a sample is not working time
  const same = prev && prev.id === job.id && (prev.status !== "choosing" || job.status === "choosing");
  const firstRun =
    same && prev.firstRun ? prev.firstRun : job.status === "running" ? { t: now, p: job.progress || 0 } : undefined;
  return { ...job, firstRun, lastAt: now, startedAt: same ? prev.startedAt : now };
}

function fmt(sec: number): string {
  if (sec < 10) return "a few seconds";
  if (sec < 60) return `about ${Math.round(sec / 5) * 5} s`;
  const m = Math.floor(sec / 60);
  const s = Math.round((sec - m * 60) / 10) * 10;
  return s ? `about ${m} min ${s} s` : `about ${m} min`;
}

export default function Progress({ job }: { job: Tracked }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);

  const pct = Math.round((job.progress || 0) * 100);
  const elapsed = Math.max(0, Math.round((now - job.startedAt) / 1000));
  let eta = "";
  if (job.status === "queued") {
    eta = "Starting…";
  } else if (job.firstRun) {
    const dp = (job.progress || 0) - job.firstRun.p;
    const dt = (job.lastAt - job.firstRun.t) / 1000;
    if (dp >= 0.03 && dt >= 2) {
      const left = ((1 - (job.progress || 0)) * dt) / dp - (now - job.lastAt) / 1000;
      eta = `${fmt(Math.max(left, 1))} left`;
    } else {
      eta = "Estimating time left…";
    }
  }

  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="top">
        <span className="pct">{pct}%</span>
        <span className="small">{job.message}</span>
        <span className="eta small">{eta}</span>
      </div>
      <div className="bar">
        <div className="fill" style={{ width: `${Math.max(pct, 3)}%` }} />
      </div>
      <p className="muted small">
        {job.status === "queued"
          ? "Waking up the GPU. This takes up to a minute when nobody has used the site for a while."
          : `Running for ${elapsed} s. You can keep this tab open; closing it is fine too, the work continues.`}
      </p>
    </div>
  );
}
