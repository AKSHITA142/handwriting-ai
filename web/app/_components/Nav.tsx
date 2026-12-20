export default function Nav({ email, onSignOut }: { email?: string; onSignOut?: () => void }) {
  return (
    <nav className="nav">
      <div className="nav-inner">
        <a className="logo" href="#top">
          <span className="logo-mark" aria-hidden>
            a
          </span>
          My Handwriting
        </a>
        {!email && (
          <div className="nav-links">
            <a href="#how">How it works</a>
            <a href="#start">Get started</a>
          </div>
        )}
        <div className="nav-right">
          {email ? (
            <>
              <span className="small muted">{email}</span>
              <button onClick={onSignOut}>Sign out</button>
            </>
          ) : (
            <a className="button" href="#start">
              Sign in
            </a>
          )}
        </div>
      </div>
    </nav>
  );
}
