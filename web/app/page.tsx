"use client";

import { useEffect, useState } from "react";
import { DEV_TOKEN } from "@/lib/config";
import { supabase } from "@/lib/supabase";
import AuthDialog from "./_components/AuthDialog";
import Landing from "./_components/Landing";
import Nav from "./_components/Nav";
import Workspace from "./_components/Workspace";

export default function Home() {
  // without Supabase (local dev token, or not configured) there is nothing to wait for
  const [ready, setReady] = useState(!supabase || !!DEV_TOKEN);
  const [token, setToken] = useState<string | null>(DEV_TOKEN || null);
  const [email, setEmail] = useState(DEV_TOKEN ? "local test user" : "");
  const [joining, setJoining] = useState(false); // the sign-up pop-up is open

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
      if (session) setJoining(false);
    });
    return () => data.subscription.unsubscribe();
  }, []);

  const signOut = () => supabase?.auth.signOut();

  if (!ready) {
    return <main className="wrap muted">Loading…</main>;
  }
  if (!token && !supabase) {
    return (
      <main className="wrap">
        <p className="error">Sign-in is not set up yet (missing Supabase settings).</p>
      </main>
    );
  }
  return (
    <>
      <Nav email={token ? email : undefined} onSignOut={signOut} onStart={() => setJoining(true)} />
      <main>
        {token ? (
          // a new user remounts everything (no state leaks between accounts)
          <Workspace key={email} token={token} />
        ) : (
          <Landing onStart={() => setJoining(true)} />
        )}
      </main>
      {!token && joining && <AuthDialog onClose={() => setJoining(false)} />}
    </>
  );
}
