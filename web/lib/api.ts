import { API_URL } from "./config";

export type Job = {
  id: string;
  kind: "profile" | "generate" | "ocr";
  status: "queued" | "choosing" | "running" | "done" | "failed";
  progress: number;
  message: string;
  result: Record<string, unknown> | null;
  error: string | null;
  /** While choosing a writing sample: time until the server uses the recommended one. */
  seconds_left?: number;
};

/** One way our writer can copy this person's handwriting. */
export type Sample = { name: string; url: string };

export type Extraction = {
  text: string;
  source: string;
  pages: number;
  skipped: Record<string, number>;
  notes: string[];
  seconds: number;
};

export type Profile = {
  lines_found: number;
  good_lines: number;
  references: number;
  missing_chars: string;
  warnings: string[];
  // only from the new pipeline
  samples?: Sample[];
  recommended?: string;
  pick?: string | null;
  picked_by?: "user" | "timer" | null;
};

export type Me = {
  user: string;
  profile: Profile | null;
  active_job: Job | null;
  gpu_available: boolean;
  limits: { max_text_chars: number; templates: string[]; profile_pages: [number, number] };
};

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

/** Calls our backend with the user's sign-in token. Throws ApiError with a message fit for users. */
export async function api<T>(token: string, path: string, init: RequestInit = {}): Promise<T> {
  let r: Response;
  try {
    r = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { ...(init.headers || {}), Authorization: `Bearer ${token}` },
    });
  } catch {
    throw new ApiError("Can't reach the server. Check your internet connection and try again.", 0);
  }
  if (!r.ok) {
    let msg = "Something went wrong. Please try again.";
    try {
      const body = await r.json();
      if (typeof body.detail === "string") msg = body.detail;
    } catch {}
    throw new ApiError(msg, r.status);
  }
  const type = r.headers.get("content-type") || "";
  return (type.includes("application/json") ? r.json() : r.blob()) as Promise<T>;
}

export function postJson<T>(token: string, path: string, body: unknown): Promise<T> {
  return api<T>(token, path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** Ask for a job's status until it is done or failed. */
export async function waitForJob(
  token: string,
  id: string,
  onUpdate: (job: Job) => void,
  isCancelled: () => boolean = () => false,
): Promise<Job> {
  let misses = 0;
  for (;;) {
    if (isCancelled()) throw new ApiError("cancelled", -1);
    try {
      const job = await api<Job>(token, `/jobs/${id}`);
      misses = 0;
      onUpdate(job);
      if (job.status === "done" || job.status === "failed") return job;
    } catch (e) {
      // a few network blips are fine; the job keeps running on the server
      if (++misses >= 5) throw e;
    }
    await new Promise((res) => setTimeout(res, 1500));
  }
}

export function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
