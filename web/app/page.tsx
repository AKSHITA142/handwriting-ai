"use client";

import { useEffect, useState } from "react";
import { DEV_TOKEN } from "@/lib/config";
import { supabase } from "@/lib/supabase";
import AuthForm from "./_components/AuthForm";
import Workspace from "./_components/Workspace";

export default function Home() {
  // without Supabase (local dev token, or not configured) there is nothing to wait for
  const [ready, setReady] = useState(!supabase || !!DEV_TOKEN);
  const [token, setToken] = useState<string | null>(DEV_TOKEN || null);
  const [email, setEmail] = useState(DEV_TOKEN ? "local test user" : "");

  useEffect(() => {
    if (DEV_TOKEN || !supabase) return;
    supabase.auth.getSession().then(({ data }) => {
      setToken(data.session?.access_token ?? null);
      setEmail(data.session?.user.email ?? "");
      setReady(true);
    });
    // keeps the token fresh (Supabase refreshes it about every hour)
    const { data } = supabase.auth.onAuthStateChange((_event, session) => {
      setToken(session?.access_token ?? null);
      setEmail(session?.user.email ?? "");
    });
    return () => data.subscription.unsubscribe();
  }, []);

  return (
    <main className="page">
      <header className="hero">
        <h1>My Handwriting</h1>
        <p className="muted">Turn notes, PDFs and photos into pages written in your own handwriting.</p>
      </header>
      {!ready ? (
        <p className="muted">Loading…</p>
      ) : token ? (
        <Workspace
          // a new user remounts everything (no state leaks between accounts)
          key={email}
          token={token}
          email={email}
          onSignOut={() => supabase?.auth.signOut()}
        />
      ) : supabase ? (
        <AuthForm />
      ) : (
        <p className="error">Sign-in is not set up yet (missing Supabase settings).</p>
      )}
      <footer className="muted small">
        English only for now · tables, maths and diagrams are coming in later versions
      </footer>
    </main>
  );
}
