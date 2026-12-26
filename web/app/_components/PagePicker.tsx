"use client";

import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { TEMPLATE_NAMES } from "@/lib/config";

export type OwnPage = { id: string; template: string; ruled: boolean; lines: number; thumb_url: string; note?: string };

const MAX_MB = 15;

/** Choose our ready-made paper or the user's own blank notebook page (photo). */
export default function PagePicker({
  token,
  templates,
  value,
  onChange,
  disabled,
}: {
  token: string;
  templates: string[];
  value: string;
  onChange: (template: string) => void;
  disabled: boolean;
}) {
  const [own, setOwn] = useState<OwnPage[]>([]);
  const [thumbs, setThumbs] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    api<{ pages: OwnPage[] }>(token, "/me/pages")
      .then((r) => setOwn(r.pages))
      .catch(() => {});
  }, [token]);

  // thumbnails need the sign-in header, so load them as blobs
  useEffect(() => {
    own.forEach((p) => {
      if (thumbs[p.id]) return;
      api<Blob>(token, p.thumb_url)
        .then((b) => setThumbs((t) => ({ ...t, [p.id]: URL.createObjectURL(b) })))
        .catch(() => {});
    });
  }, [own, thumbs, token]);

  async function upload(file: File | undefined) {
    if (!file) return;
    setError("");
    setNote("");
    if (file.size > MAX_MB * 1024 * 1024) return setError(`Photos must be under ${MAX_MB} MB.`);
    const form = new FormData();
    form.append("file", file, file.name);
    setBusy(true);
    try {
      const page = await api<OwnPage>(token, "/me/pages", { method: "POST", body: form });
      setOwn((list) => [page, ...list.filter((p) => p.id !== page.id)]);
      setNote(page.note || "");
      onChange(page.template);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  }

  async function remove(p: OwnPage) {
    try {
      await api(token, `/me/pages/${p.id}`, { method: "DELETE" });
      setOwn((list) => list.filter((x) => x.id !== p.id));
      if (value === p.template) onChange(templates[0]);
    } catch (e) {
      setError((e as ApiError).message);
    }
  }

  return (
    <>
      <div className="tiles" role="radiogroup" aria-label="Paper">
        {templates.map((t) => (
          <label key={t} className={`tile ${value === t ? "on" : ""}`}>
            <input type="radio" name="paper" checked={value === t} disabled={disabled} onChange={() => onChange(t)} />
            <span className={`paper ${t}`} />
            {TEMPLATE_NAMES[t] || t}
          </label>
        ))}
        {own.map((p) => (
          <label key={p.id} className={`tile ${value === p.template ? "on" : ""}`}>
            <input
              type="radio"
              name="paper"
              checked={value === p.template}
              disabled={disabled}
              onChange={() => onChange(p.template)}
            />
            <span className="paper">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              {thumbs[p.id] && <img src={thumbs[p.id]} alt="Your notebook page" />}
            </span>
            {p.ruled ? `My page · ${p.lines} lines` : "My page · plain"}
            <button
              type="button"
              className="remove"
              aria-label="Remove this page"
              disabled={disabled}
              onClick={(e) => {
                e.preventDefault();
                remove(p);
              }}
            >
              ✕
            </button>
          </label>
        ))}
        <label className={`tile ${busy || disabled ? "dim" : ""}`}>
          <span className="paper add">{busy ? "…" : "+"}</span>
          {busy ? "Straightening page…" : "Upload my own page"}
          <input
            type="file"
            accept="image/*,.heic,.heif"
            hidden
            disabled={busy || disabled}
            onChange={(e) => {
              upload(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      </div>
      <p className="muted small">
        Own page: take a photo of an <b>empty</b> notebook page, with the whole page in the picture. It does not have to
        be straight: we crop it, straighten it, remove shadows, and write on its lines.
      </p>
      {note && <p className="info small">{note}</p>}
      {error && <p className="error small">{error}</p>}
    </>
  );
}
