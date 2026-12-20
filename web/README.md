# Website (Next.js)

One page: sign in → 1. teach it your handwriting → 2. paste text or upload a PDF / photo → 3. download the PDF.
It only talks to our API (`server/` on Modal) and to Supabase for sign-in.

## Run locally without any accounts (fake GPU, costs nothing)

```bash
# terminal 1, from the repo root
python tools/serve_fake_api.py            # needs: pip install uvicorn
# terminal 2
cd web && cp .env.example .env.local      # then switch .env.local to the two "local testing" lines
npm install && npm run dev                # http://localhost:3000
```

## Settings (see .env.example)

| Name | What |
|---|---|
| `NEXT_PUBLIC_API_URL` | the Modal API URL |
| `NEXT_PUBLIC_SUPABASE_URL` | Supabase → Project Settings → API |
| `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` | Supabase publishable key (or the older anon key as `NEXT_PUBLIC_SUPABASE_ANON_KEY`). It is meant to be public |

Everything `NEXT_PUBLIC_` ends up in the browser, so never put a secret key here.
