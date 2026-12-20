// Values come from web/.env.local (local) or the Vercel project settings (live).
// NEXT_PUBLIC_* values are baked into the browser bundle, so never put secrets here.
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8010").replace(/\/$/, "");
export const SUPABASE_URL = process.env.NEXT_PUBLIC_SUPABASE_URL || "";
// Supabase calls it the "publishable" key now (older projects: "anon" key); accept either name
export const SUPABASE_KEY =
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY || process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || "";

// Local testing only: talk to the fake API (tools/serve_fake_api.py) without Supabase.
// `next build` sets NODE_ENV=production, so this is always empty on the live site.
export const DEV_TOKEN =
  process.env.NODE_ENV === "development" ? process.env.NEXT_PUBLIC_DEV_TOKEN || "" : "";

export const TEMPLATE_NAMES: Record<string, string> = {
  ruled: "Ruled notebook",
  ruled_wide: "Wide-ruled notebook",
  plain: "Plain paper",
};
