import AuthForm from "./AuthForm";
import Demo from "./Demo";

const STEPS = [
  { icon: "✍️", title: "Show us your handwriting", text: "Upload photo of page you wrote. We copy your writing in a few ways and you pick the best one." },
  { icon: "📄", title: "Add what to write", text: "Paste text, or upload a PDF, a photo of a book page or a screenshot. Check the text before writing." },
  { icon: "📓", title: "Pick the paper", text: "Ruled, wide-ruled or plain, or upload a photo of your own blank notebook page." },
  { icon: "⬇️", title: "Download your PDF", text: "Watch the progress live. Your notes come back as a PDF in your handwriting." },
];

export default function Landing({ onStart }: { onStart: () => void }) {
  return (
    <div className="wrap" id="top">
      <section className="hero">
        <div className="floaty f1">
          <span className="icon" style={{ background: "#e8efff" }}>✍️</span>
          <span>
            <b>Learned your style</b>
            21 clear lines · slant 14°
          </span>
        </div>
        <div className="floaty f2">
          <span className="icon" style={{ background: "#fff1dc" }}>📓</span>
          <span>
            <b>Your own notebook</b>
            30 ruled lines found
          </span>
        </div>
        <div className="floaty f3">
          <span className="icon" style={{ background: "#e6f6ec" }}>✅</span>
          <span>
            <b>PDF ready</b>
            3 pages · Biology notes
          </span>
        </div>
        <div className="floaty f4">
          <span className="icon" style={{ background: "#efeafe" }}>⏱️</span>
          <span>
            <b>Writing… 68%</b>
            about 20 s left
          </span>
        </div>

        <span className="badge">✨ Learns from your own notebook pages</span>
        <h1>
          Turn any notes into <span className="accent">your handwriting.</span>
        </h1>
        <p className="lead">
          Paste text or upload a PDF, photo or screenshot. Pick a notebook page. Get back a PDF that looks like you
          wrote it.
        </p>
        <button className="primary big" onClick={onStart}>
          ✍️ Get started free
        </button>
        <p className="fine">Free to use. English for now; tables, maths and diagrams are coming in later versions.</p>
      </section>

      <Demo />

      <h2 className="section-title" id="how">
        How it works
      </h2>
      <div className="steps">
        {STEPS.map((s, i) => (
          <div className="card" key={s.title}>
            <div className="card-head">
              <span className="step">{i + 1}</span>
              <span style={{ fontSize: "1.4rem" }} aria-hidden>
                {s.icon}
              </span>
            </div>
            <h3>{s.title}</h3>
            <p className="muted small">{s.text}</p>
          </div>
        ))}
      </div>

      <div className="auth-wrap" id="start">
        <div className="pitch">
          <h2>Start writing in a few minutes</h2>
          <p className="muted">Create a free account to keep your handwriting style and your notebook pages.</p>
          <ul className="ticks">
            <li>Your handwriting is learned once and saved</li>
            <li>Use our pages or your own notebook</li>
            <li>See live progress and time left</li>
          </ul>
        </div>
        <AuthForm />
      </div>
    </div>
  );
}
