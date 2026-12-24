"use client";

import { useEffect, useRef, useState } from "react";
import { api, Sample } from "@/lib/api";

type Props = {
  token: string;
  samples: Sample[];
  recommended: string;
  picked: string | null;
  /** Text is waiting: seconds until the server goes on by itself. Not given = no hurry. */
  secondsLeft?: number;
  disabled?: boolean;
  onPick: (name: string) => void;
  /** Every sample is on the user's screen. */
  onShown?: () => void;
};

export default function SamplePicker({ token, samples, recommended, picked, secondsLeft, disabled, onPick, onShown }: Props) {
  const [urls, setUrls] = useState<Record<string, string>>({});
  const [failed, setFailed] = useState(false);
  const [left, setLeft] = useState(secondsLeft);
  const shown = useRef(false);

  // the pictures need the sign-in header, so fetch them as blobs
  useEffect(() => {
    let gone = false;
    const made: string[] = [];
    Promise.all(
      samples.map(async (s) => {
        const url = URL.createObjectURL(await api<Blob>(token, s.url));
        made.push(url);
        return [s.name, url] as const;
      }),
    )
      .then((all) => !gone && setUrls(Object.fromEntries(all)))
      .catch(() => !gone && setFailed(true));
    return () => {
      gone = true;
      made.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [token, samples]);

  const ready = samples.every((s) => urls[s.name]);

  // the time to choose starts when the samples can really be seen, not in a tab in the background
  useEffect(() => {
    if (!ready || !onShown) return;
    const tell = () => {
      if (shown.current || document.visibilityState !== "visible") return;
      shown.current = true;
      onShown();
    };
    tell();
    document.addEventListener("visibilitychange", tell);
    return () => document.removeEventListener("visibilitychange", tell);
  }, [ready, onShown]);

  // count down between two answers of the server; the server's number always wins
  useEffect(() => {
    if (secondsLeft === undefined) return;
    const end = Date.now() + secondsLeft * 1000;
    const tick = () => setLeft(Math.max(0, Math.ceil((end - Date.now()) / 1000)));
    const first = setTimeout(tick, 0);
    const id = setInterval(tick, 250);
    return () => {
      clearTimeout(first);
      clearInterval(id);
    };
  }, [secondsLeft]);

  return (
    <div className="picker">
      {secondsLeft !== undefined && (
        <p className="small" aria-live="off">
          {!ready && !failed ? (
            "Loading your samples…"
          ) : left ? (
            <>
              Click the one you like best to start writing. If you don&apos;t choose, we start with the recommended one in{" "}
              <b className="count">{left} s</b>.
            </>
          ) : (
            "Starting with the recommended one…"
          )}
        </p>
      )}
      <div className="samples">
        {samples.map((s) => (
          <button
            key={s.name}
            type="button"
            className={`sample-card ${picked === s.name ? "on" : ""}`}
            disabled={disabled}
            aria-pressed={picked === s.name}
            aria-label={`Sample ${s.name}${s.name === recommended ? ", recommended" : ""}`}
            onClick={() => onPick(s.name)}
          >
            <span className="sample-head">
              <b>{s.name}</b>
              {s.name === recommended && <span className="tag">Recommended</span>}
              {picked === s.name && <span className="tag used">In use</span>}
            </span>
            {urls[s.name] ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={urls[s.name]} alt="" />
            ) : (
              <span className="muted small">{failed ? "The picture did not load" : "…"}</span>
            )}
          </button>
        ))}
      </div>
    </div>
  );
}
