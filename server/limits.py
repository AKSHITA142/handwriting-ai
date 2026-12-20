"""Limits that keep a free app inside Modal's free monthly credit and stop one user hogging the GPU.
Change them here only."""

# style profile
PROFILE_MIN_PAGES = 2
PROFILE_MAX_PAGES = 8
PROFILE_MIN_GOOD_LINES = 8            # fewer clear lines than this -> ask for better photos
PROFILE_MIN_REFERENCES = 3            # line_writer rotates 3 references per page

# uploads
MAX_UPLOAD_MB = 15
MAX_IMAGE_SIDE = 4000                 # bigger photos are scaled down before saving

# generation
MAX_TEXT_CHARS = 12000                # about 5 notebook pages of handwriting
TEMPLATES = ("ruled", "ruled_wide", "plain")
MAX_CUSTOM_PAGES = 6                  # the user's own blank notebook pages kept per user (oldest removed)

# per user per day (UTC)
DAILY = {"profile": 3, "generate": 15, "ocr": 30, "page": 10}

# a job that has been "running" longer than this is treated as dead
JOB_STALE_SECONDS = 45 * 60

# ---- site-wide monthly GPU budget (keeps the app inside Modal's free credit) ----------------
# Modal free credit: $1/month without a card, $30/month with one. Set GPU_BUDGET_USD in the Modal
# secret to change it without code changes. Leave a margin for the API container and storage.
import os as _os
MONTHLY_GPU_BUDGET_USD = float(_os.environ.get("GPU_BUDGET_USD", "0.80"))
# T4 is $0.000150/s; GPU containers also bill CPU + memory (~10 GiB). Rounded UP on purpose.
GPU_COST_PER_SECOND = 0.00019
GPU_IDLE_SECONDS = 120          # a GPU stays up this long after a job; charged to every job (worst case)
