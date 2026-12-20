"""v1 end to end: text + style profile -> handwritten PDF.

    plan_lines (word wrap with the writer's character width)
 -> write_lines (Eruku, batched, quality check + retry)
 -> compose_pages (notebook template, natural variation) -> PDF
"""
from __future__ import annotations

import time

from ml.core.types import StyleProfile
from ml.generate.eruku_fast import FastEruku
from ml.generate.line_writer import ReadFn, write_lines
from ml.layout.compose import compose_pages, page_geometry, save_pdf, Template, TEMPLATES
from ml.layout.planner import plan_lines


def text_to_pdf(text: str, profile: StyleProfile, fe: FastEruku, out_pdf: str, template: str | Template = "ruled",
                read_fn: ReadFn | None = None, k_refs: int = 3, max_batch: int = 12, seed: int = 7,
                progress=None, log=print) -> dict:
    t0 = time.time()
    tpl = TEMPLATES[template] if isinstance(template, str) else template      # Template: the user's own page
    geo = page_geometry(profile, tpl)
    char_w = profile.avg_char_width_px or 17.0
    planned = plan_lines(text, geo["capacity_64"], char_w)
    texts = [pl.text for pl in planned]
    generated = write_lines(fe, profile, texts, read_fn=read_fn, k_refs=k_refs, max_batch=max_batch,
                            progress=progress, log=log)
    t_gen = time.time() - t0
    pages = compose_pages(planned, [g.image if g else None for g in generated], profile, tpl, seed)
    save_pdf(pages, out_pdf)
    done = [g for g in generated if g]
    return {
        "pages": len(pages), "lines": len(done), "seconds_total": round(time.time() - t0, 1),
        "seconds_generation": round(t_gen, 1),
        "seconds_per_line": round(t_gen / max(1, len(done)), 2),
        "mean_cer": round(sum(g.cer for g in done) / max(1, len(done)), 3),
        "retried": sum(g.attempts > 1 for g in done),
        "page_images": pages, "planned": planned, "generated": generated,
    }
