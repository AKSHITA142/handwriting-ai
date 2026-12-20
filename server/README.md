# Backend (Modal)

```
Next.js app ──HTTPS──> api (CPU, FastAPI) ──spawn──> Writer (T4: Eruku + TrOCR)   profile, PDF
                          │                 └──spawn──> Reader (T4: PaddleOCR-VL)  photos, scans
                          └── Volume handwriting-data (uploads, profiles, PDFs) + Dict handwriting-jobs (status)
```

| File | What |
|---|---|
| `modal_app.py` | images, GPU workers, API container |
| `api.py` | HTTP endpoints (list at the top of the file) |
| `worker.py` | what each job does (shared by Modal and the local test) |
| `jobs.py` | job status, one running job per user, daily limits |
| `auth.py` | Supabase token check (+ DEV_KEY for testing) |
| `alerts.py` | Emails the owner at 50% / 80% / 100% of `GPU_BUDGET_USD` (via Resend). Users only see "busy, try later" |
| `limits.py` | all limits in one place |

## Deploy

```bash
modal secret create --force handwriting-secrets DEV_KEY=<random string> GPU_BUDGET_USD=20 \
    RESEND_API_KEY=<resend key> ALERT_EMAIL=<your email>
modal deploy server/modal_app.py
python tools/day5_smoke.py --url <api url> --key <DEV_KEY> --pages p1.jpg p2.jpg p3.jpg
```

Day 6 adds `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `ALLOWED_ORIGINS` (the Vercel URL, comma-separated with `http://localhost:3000`) to the secret. The website is in `web/` (see web/README.md).
`--force` replaces the whole secret, so always pass every value again.
**Remove `DEV_KEY` before real users arrive.**

## Local test (no GPU, no Modal)

```bash
python tools/test_api_local.py <dir of handwriting line crops> <digital.pdf> /tmp/work
```

## Cost (Modal free credit, ~$30/month)
T4 ≈ $0.59/hour, billed per second. A one-page job is ~30–60 s of GPU plus up to ~2 min of cold start
if no GPU is warm, so roughly 2–3 cents. GPUs shut down 2 minutes after the last job. One GPU of each
kind at most (`MAX_WRITERS`, `MAX_READERS`); raise later.
