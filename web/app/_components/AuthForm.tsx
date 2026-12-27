"use client";

import { useState } from "react";
import { supabase } from "@/lib/supabase";

export default function AuthForm({ first = "signin" }: { first?: "signin" | "signup" }) {
  const [mode, setMode] = useState(first);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [info, setInfo] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!supabase) return;
    setBusy(true);
    setError("");
    setInfo("");
    const { data, error } =
      mode === "signin"
        ? await supabase.auth.signInWithPassword({ email, password })
        : await supabase.auth.signUp({ email, password });
    setBusy(false);
    if (error) {
      setError(error.message);
    } else if (mode === "signup" && !data.session) {
      setInfo("Check your email and click the link to confirm your account, then sign in.");
      setMode("signin");
    }
  }

  return (
    <form className="card" onSubmit={submit}>
      <h2>{mode === "signin" ? "Sign in" : "Create your account"}</h2>
      <label>
        Email
        <input type="email" required autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} />
      </label>
      <label>
        Password
        <input
          type="password"
          required
          minLength={6}
          autoComplete={mode === "signin" ? "current-password" : "new-password"}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
        />
      </label>
      {error && <p className="error">{error}</p>}
      {info && <p className="info">{info}</p>}
      <button className="primary big" disabled={busy}>
        {busy ? "Please wait…" : mode === "signin" ? "Sign in" : "Create account"}
      </button>
      <p className="muted small">
        {mode === "signin" ? "New here? " : "Already have an account? "}
        <button type="button" className="link" onClick={() => setMode(mode === "signin" ? "signup" : "signin")}>
          {mode === "signin" ? "Create an account" : "Sign in"}
        </button>
      </p>
    </form>
  );
}
