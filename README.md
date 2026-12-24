# handwriting-ai

**AI-Powered Personalized Handwriting Generation System**

Upload a few notebook pages of your own handwriting, then give it any content — pasted text, a PDF,
or a photo of a textbook page — and get back a PDF of that content written in *your* handwriting on a
notebook template.

## Main pipeline (new)

Photo of handwriting -> clean lines -> Eruku -> blue ballpoint ink -> notebook pages. Code: `ml/handwriting/`,
commands: `tools/my_handwriting.py` (how to use it is at the top of that file), test: `tools/test_pipeline.py`, `tools/test_ballpoint.py`.
The website uses it as well: the user picks one of up to four writing samples, or after 45 seconds the recommended one is
used. The older pipeline (described below, `ml/pipeline.py`) is kept and can be switched back on (see `server/README.md`).

## How it works

```
your handwriting pages ──> style profile (line extraction, quality check, reference selection)
content (text / PDF / photo) ──> clean blocks (headings, paragraphs, bullets)
                                      │
                    word wrap with your character width
                                      │
          Eruku (few-shot handwriting generation, batched + KV-cached)
                                      │
         read-back quality check (TrOCR) + retry with another reference
                                      │
          notebook page layout with natural variation ──> PDF
```

| Part | Tech |
|---|---|
| Handwriting generation | Eruku (T5 + VAE), custom fast decoder: ~0.4–0.8 s per line on a T4 |
| Quality check | TrOCR-large-handwritten |
| Content extraction | pdfplumber (digital PDFs), PaddleOCR-VL (photos, scans) |
| Backend | FastAPI + GPU workers on Modal |
| Frontend | Next.js + Supabase (in progress) |

## Repository

| Folder | What |
|---|---|
| `ml/` | the pipeline: `style/` profile, `content/` extraction, `generate/` Eruku, `layout/` pages, `pipeline.py` |
| `server/` | API and GPU workers (see `server/README.md`) |
| `notebooks/` | Kaggle notebooks for each development day |
| `tools/` | notebook builders and test scripts |

## Roadmap

- **v1** text (headings, paragraphs, bullets) — in progress
- **v2** tables · **v3** maths · **v4** diagrams
- Hindi support
