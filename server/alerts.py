"""Emails the owner (not the users) as the monthly GPU budget gets used up.

One email per threshold per month: at 50%, at 80% and when the cap is reached. Sent through Resend
(https://resend.com, free tier). Needs two values in the Modal secret:
    RESEND_API_KEY   a Resend API key with "Sending access" only
    ALERT_EMAIL      where the alerts go (must be the email of your Resend account while you use
                     Resend's test sender, onboarding@resend.dev)
If either is missing, alerts are silently off; nothing else changes.
"""
from __future__ import annotations

import os
from typing import Callable

from server import limits

THRESHOLDS = (0.5, 0.8, 1.0)
SENDER = "Handwriting AI <onboarding@resend.dev>"


def send_resend(subject: str, text: str) -> None:
    import httpx
    key, to = os.environ.get("RESEND_API_KEY"), os.environ.get("ALERT_EMAIL")
    if not key or not to:
        return
    r = httpx.post("https://api.resend.com/emails", timeout=10,
                   headers={"Authorization": f"Bearer {key}"},
                   json={"from": SENDER, "to": [to], "subject": subject, "text": text})
    r.raise_for_status()


def _message(spent: float, budget: float, level: float) -> tuple[str, str]:
    pct = int(level * 100)
    if level >= 1.0:
        subject = f"Handwriting AI: monthly GPU budget reached (${spent:.2f} of ${budget:.2f})"
        first = ("New handwriting jobs are now PAUSED. Users see a short 'service is busy, please try "
                 "again later' message. Pasted text and digital PDFs still extract fine.")
    else:
        subject = f"Handwriting AI: {pct}% of monthly GPU budget used (${spent:.2f} of ${budget:.2f})"
        first = "Everything is still running. This is an early warning."
    text = (f"{first}\n\n"
            f"Estimated GPU spend this month: ${spent:.2f}\n"
            f"Your cap (GPU_BUDGET_USD): ${budget:.2f}\n\n"
            "Our estimate is rounded UP, so the real bill on Modal is usually lower. Check it at\n"
            "https://modal.com/settings -> Usage & billing.\n\n"
            "To raise the cap, update GPU_BUDGET_USD in the Modal secret 'handwriting-secrets'\n"
            "(keep it below Modal's usage limit). It resets by itself on the 1st of next month (UTC).\n")
    return subject, text


def check(store, send: Callable[[str, str], None] | None = None) -> None:
    """Send at most one email for the highest newly crossed threshold. Never raises."""
    try:
        budget = limits.MONTHLY_GPU_BUDGET_USD
        if budget <= 0:
            return
        spent = store.spend_this_month()
        crossed = [t for t in THRESHOLDS if spent >= t * budget]
        if not crossed:
            return
        keys = {t: f"alert:{store._month()}:{int(t * 100)}" for t in crossed}
        new = [t for t in crossed if not store.s.get(keys[t])]
        if not new:
            return
        for t in crossed:                    # mark first, so parallel requests don't email twice
            store.s[keys[t]] = True
        try:
            (send or send_resend)(*_message(spent, budget, max(new)))
        except Exception:
            for t in new:                    # try again on a later request
                store.s[keys[t]] = False
    except Exception:
        pass
