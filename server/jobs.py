"""Job records + daily usage, kept in any dict-like store.

On Modal the store is a modal.Dict shared by the API and the GPU workers; in tests it is a plain dict.
A job: {id, user, kind, status: queued|choosing|running|done|failed, progress 0..1, message, result, error,
        call_id, created, updated}
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, MutableMapping

from server import limits


class LimitError(Exception):
    """Shown to the user as-is (HTTP 429/409)."""


class JobStore:
    def __init__(self, store: MutableMapping[str, Any]):
        self.s = store
        self.before_finish = None     # set by the GPU workers: publish the files before the user is told "done"
        self.on_stale = None          # set by the API: cancels the GPU call of a job we give up on

    # ---- jobs -------------------------------------------------------------------------------
    def create(self, user: str, kind: str, **extra) -> dict:
        now = time.time()
        job = {"id": uuid.uuid4().hex[:16], "user": user, "kind": kind, "status": "queued", "progress": 0.0,
               "message": "Waiting for a free GPU", "result": None, "error": None, "call_id": None,
               "created": now, "updated": now, **extra}
        self.s[f"job:{job['id']}"] = job
        return job

    def get(self, job_id: str) -> dict | None:
        return self.s.get(f"job:{job_id}")

    def update(self, job_id: str, **fields) -> dict:
        job = dict(self.get(job_id) or {})
        job.update(fields, updated=time.time())
        self.s[f"job:{job_id}"] = job
        return job

    def progress(self, job_id: str, frac: float, message: str | None = None) -> None:
        f = {"status": "running", "progress": round(max(0.0, min(1.0, frac)), 3)}
        if message:
            f["message"] = message
        self.update(job_id, **f)

    def finish(self, job_id: str, result: dict, message: str = "Done") -> None:
        if self.before_finish:
            self.before_finish()
        self.update(job_id, status="done", progress=1.0, result=result, message=message)
        self._clear_active(job_id)

    def fail(self, job_id: str, error: str) -> None:
        self.update(job_id, status="failed", error=error, message=error)
        self._clear_active(job_id)

    def call_of(self, job: dict) -> str | None:
        """The running call of a job; the writer's own once it was started by the wait for a choice."""
        return self.s.get(f"call:{job['id']}") or job.get("call_id")

    # ---- choosing a writing sample ----------------------------------------------------------
    # Kept outside the job record: the API writes these while the waiting worker updates the job.
    def samples_seen(self, job_id: str) -> None:
        """The samples are on the user's screen: the time to choose starts now. Only the first call counts."""
        if not self.s.get(f"seen:{job_id}"):
            self.s[f"seen:{job_id}"] = time.time()

    def choose(self, job_id: str, sample: str) -> None:
        self.s[f"choice:{job_id}"] = sample

    def chosen(self, job_id: str) -> str | None:
        return self.s.get(f"choice:{job_id}")

    def seconds_left(self, job: dict) -> float:
        """Until the recommended sample is used. The user sees at most CHOOSE_SECONDS."""
        seen = self.s.get(f"seen:{job['id']}")
        end = seen + limits.CHOOSE_SECONDS if seen else job["created"] + limits.CHOOSE_SECONDS + limits.CHOOSE_GRACE
        return end - time.time()

    # ---- one active GPU job per user --------------------------------------------------------
    def active(self, user: str) -> dict | None:
        jid = self.s.get(f"active:{user}")
        job = self.get(jid) if jid else None
        if not job or job["status"] in ("done", "failed"):
            return None
        if self.give_up_if_stale(job):
            return None
        return job

    def give_up_if_stale(self, job: dict) -> bool:
        if time.time() - job["updated"] <= limits.JOB_STALE_SECONDS:
            return False
        try:
            if self.on_stale:
                self.on_stale(job)
        except Exception:
            pass
        self.fail(job["id"], "This job stopped responding. Please try again.")
        return True

    def set_active(self, user: str, job_id: str) -> None:
        self.s[f"active:{user}"] = job_id

    def _clear_active(self, job_id: str) -> None:
        job = self.get(job_id)
        if job and self.s.get(f"active:{job['user']}") == job_id:
            self.s[f"active:{job['user']}"] = None

    # ---- daily usage ------------------------------------------------------------------------
    def take(self, user: str, kind: str, n: int = 1) -> None:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = f"usage:{user}:{day}:{kind}"
        used = self.s.get(key) or 0
        cap = limits.DAILY[kind]
        if used + n > cap:
            raise LimitError(f"Daily limit reached ({cap} {kind} requests per day). Please try again tomorrow.")
        self.s[key] = used + n

    # ---- site-wide monthly GPU budget -------------------------------------------------------
    # One key per worker kind ("writer", "reader"): each kind runs at most one container
    # (modal_app.MAX_WRITERS/MAX_READERS), so there is only ever one writer per key.
    @staticmethod
    def _month() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def add_gpu_seconds(self, worker: str, seconds: float, idle: bool = True) -> float:
        """Record GPU time as dollars (rounded up: includes the idle time after the job)."""
        secs = seconds + (limits.GPU_IDLE_SECONDS if idle else 0)
        usd = secs * limits.GPU_COST_PER_SECOND
        key = f"spend:{self._month()}:{worker}"
        self.s[key] = round((self.s.get(key) or 0.0) + usd, 6)
        return usd

    def spend_this_month(self) -> float:
        return sum(self.s.get(f"spend:{self._month()}:{w}") or 0.0 for w in ("writer", "reader", "page_reader"))

    def check_budget(self) -> None:
        if self.spend_this_month() >= limits.MONTHLY_GPU_BUDGET_USD:
            # Users never see anything about money; the owner gets an email instead (server/alerts.py).
            raise LimitError("The service is busy right now. Please try again later.")

    def public(self, job: dict) -> dict:
        """What the app is allowed to see."""
        out = {k: job.get(k) for k in ("id", "kind", "status", "progress", "message", "result", "error",
                                       "created", "updated")}
        if job["status"] == "choosing":
            out["seconds_left"] = round(min(limits.CHOOSE_SECONDS, max(0.0, self.seconds_left(job))), 1)
        return out
