"""Limits that keep a free app inside Modal's free monthly credit and stop one user hogging the GPU.
Change them here only."""
import os as _os

# ---- which pipeline writes ------------------------------------------------------------------
# "new" = ml/handwriting (Eruku's own strokes in blue ballpoint, the user chooses a sample); "old" = ml/pipeline.py.
# To go back:  HANDWRITING_PIPELINE=old modal deploy server/modal_app.py
# Each pipeline keeps its own handwriting profile, so switching never spoils the other one.
PIPELINE = _os.environ.get("HANDWRITING_PIPELINE", "new")
if PIPELINE not in ("new", "old"):
    raise ValueError(f"HANDWRITING_PIPELINE={PIPELINE}: use new or old")

# ---- which model reads the words in the photos of someone's writing (new pipeline only) -------
# "qwen" = Qwen3-VL reads the whole page, TrOCR is the backup; "trocr" = only TrOCR, one GPU less.
# To go back:  HANDWRITING_READER=trocr modal deploy server/modal_app.py
READER = _os.environ.get("HANDWRITING_READER", "qwen")
if READER not in ("qwen", "trocr"):
    raise ValueError(f"HANDWRITING_READER={READER}: use qwen or trocr")
READER_WAIT_SECONDS = 180             # longest wait for Qwen3-VL after TrOCR is done; then TrOCR's words are used
READER_IDLE_SECONDS = 20              # it is needed once per upload, so its GPU does not stay on for long

# choosing a writing sample, when text is waiting to be written and nothing was chosen yet
CHOOSE_SECONDS = 45                   # counted from when the samples are on the user's screen
CHOOSE_GRACE = 30                     # extra time if they never appear there (page closed)

# style profile
PROFILE_MIN_PAGES, PROFILE_MAX_PAGES = (1, 5) if PIPELINE == "new" else (2, 8)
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
MONTHLY_GPU_BUDGET_USD = float(_os.environ.get("GPU_BUDGET_USD", "0.80"))
# T4 is $0.000150/s; GPU containers also bill CPU + memory (~10 GiB). Rounded UP on purpose.
GPU_COST_PER_SECOND = 0.00019
GPU_IDLE_SECONDS = 120          # a GPU stays up this long after a job; charged to every job (worst case)
