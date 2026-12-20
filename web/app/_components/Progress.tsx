import type { Job } from "@/lib/api";

export default function Progress({ job }: { job: Job }) {
  const pct = Math.round((job.progress || 0) * 100);
  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="bar">
        <div className="fill" style={{ width: `${Math.max(pct, job.status === "queued" ? 3 : 6)}%` }} />
      </div>
      <p className="small">
        {job.message}
        {job.status === "running" && ` · ${pct}%`}
      </p>
      {job.status === "queued" && (
        <p className="muted small">Starting a GPU can take up to a minute when nobody has used the site recently.</p>
      )}
    </div>
  );
}
