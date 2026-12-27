"use client";

import Image from "next/image";
import { useEffect, useRef, useState } from "react";

/** A real example: the photo somebody uploads, and the page they get back. The page writes itself when it is seen. */
export default function Demo() {
  const page = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState(false);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    if (!page.current) return;
    const watch = new IntersectionObserver(([e]) => e.isIntersecting && setSeen(true), { threshold: 0.35 });
    watch.observe(page.current);
    return () => watch.disconnect();
  }, []);

  return (
    <section className="demo" id="demo" aria-labelledby="demo-title">
      <h2 className="section-title" id="demo-title">
        See what it does
      </h2>
      <div className="demo-pair">
        <figure className="card">
          <figcaption>
            <span className="tag used">Before</span>
            <b>You upload a photo of your handwriting</b>
          </figcaption>
          <Image src="/demo/before.webp" width={1200} height={900} alt="Photo of a few handwritten lines in a notebook" />
        </figure>
        <span className="demo-arrow" aria-hidden>
          →
        </span>
        <figure className="card">
          <figcaption>
            <span className="tag">After</span>
            <b>You get any text in that handwriting</b>
          </figcaption>
          <div ref={page} className={`demo-page ${seen && loaded ? "seen" : ""}`}>
            <Image
              src="/demo/after.webp"
              width={1200}
              height={900}
              loading="eager"
              onLoad={() => setLoaded(true)}
              alt="A generated notebook page with an essay about technology in the same handwriting"
            />
          </div>
        </figure>
      </div>
      <p className="muted small">A real example made with this website. The essay on the right was never written by hand.</p>
    </section>
  );
}
