"""Text clean-up and the shared block format every extractor produces.

Every input (pasted text, digital PDF, photo/scan) ends up as a list of Blocks:
    heading | paragraph | bullet            -> written by hand in v1
    table | math | diagram                  -> kept, but reported as "skipped" until v2/v3/v4
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ml.core.types import Block

V1_KINDS = {"heading", "paragraph", "bullet"}
COMING_IN = {"table": "v2", "math": "v3", "diagram": "v4"}

_REPLACE = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\u2026": "...", "\u00a0": " ", "\u200b": "", "\ufeff": "", "\u00ad": "",
    "\u00d7": "x", "\u00f7": "/", "\u2022": "-", "\u25cf": "-", "\u25aa": "-", "\u2023": "-",
    "\u25e6": "-", "\u2043": "-", "\u00b7": "-", "\uf0b7": "-",
}
BULLET_RE = re.compile(r"^\s*(?:[-*\u2022\u25cf\u25aa\u2023\u25e6\u2043\u00b7\uf0b7]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)])\s+")


_LATEX = {r"\times": "x", r"\cdot": ".", r"\rightarrow": "->", r"\to": "->", r"\leftarrow": "<-",
          r"\pm": "+-", r"\leq": "<=", r"\geq": ">=", r"\neq": "!=", r"\approx": "~", r"\degree": " deg",
          r"\circ": " deg", r"\%": "%", r"\,": " ", r"\;": " ", r"\ ": " "}


def _flatten_math(m: str) -> str:
    """v1 writes simple inline maths as plain text: CO_2 -> CO2, \\frac{a}{b} -> a/b, \\alpha -> alpha."""
    for a, b in _LATEX.items():
        m = m.replace(a, b)
    m = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}",
               lambda f: "/".join(x if re.fullmatch(r"\w+", x) else f"({x})" for x in f.groups()), m)
    m = re.sub(r"\\(?:mathrm|text|mathbf|operatorname|left|right)\b", "", m)
    m = re.sub(r"\\([a-zA-Z]+)", r"\1", m)                    # \alpha -> alpha
    m = re.sub(r"[_^]\{([^{}]*)\}", r"\1", m)
    m = re.sub(r"[_^]", "", m)
    return m.replace("{", "").replace("}", "")


def clean_text(s: str) -> str:
    """Characters a student would write: straight quotes, plain dashes, no invisible marks."""
    s = unicodedata.normalize("NFKC", s)
    for a, b in _REPLACE.items():
        s = s.replace(a, b)
    s = re.sub(r"^\(cid:\d+\)\s*", "- ", s)                     # PDF bullet glyph with no unicode mapping
    s = re.sub(r"\(cid:\d+\)", "", s)
    s = re.sub(r"\$+([^$]*)\$+", lambda m: _flatten_math(m.group(1)), s)   # inline maths (v1: plain text)
    s = re.sub(r"\\\((.*?)\\\)", lambda m: _flatten_math(m.group(1)), s)
    s = re.sub(r"^\*\s+", "- ", s)
    s = "".join(ch for ch in s if ch in "\n\t" or (32 <= ord(ch) < 127) or ch.isalpha())
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


@dataclass
class Extracted:
    blocks: list[Block]
    source: str                                   # "text" | "pdf_digital" | "pdf_scanned" | "image"
    pages: int = 1
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def writable(self) -> list[Block]:
        return [b for b in self.blocks if b.kind in V1_KINDS]

    @property
    def skipped(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.blocks:
            if b.kind not in V1_KINDS:
                out[b.kind] = out.get(b.kind, 0) + 1
        return out

    def summary(self) -> str:
        sk = ", ".join(f"{n} {k}(s) (coming in {COMING_IN.get(k, 'later')})" for k, n in self.skipped.items())
        return (f"{self.source}: {self.pages} page(s), {len(self.writable)} block(s) to write"
                + (f"; skipped {sk}" if sk else "") + f"; {self.seconds:.1f}s")


def text_to_blocks(text: str) -> list[Block]:
    """Pasted text / .txt / .md -> blocks.
    '# ' heading; '-', '*', '1.' lines are bullets; blank line = new paragraph;
    single newlines inside a paragraph are soft wraps (copied from PDFs/websites) and are joined."""
    blocks: list[Block] = []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for para in re.split(r"\n\s*\n", text):
        lines = [l for l in para.split("\n") if l.strip()]
        buf: list[str] = []

        def flush():
            if buf:
                blocks.append(Block("paragraph", clean_text(" ".join(buf))))
                buf.clear()

        # "Conclusion\nCells make up..." : short title-like first line directly above text = heading
        if (len(lines) >= 2 and not BULLET_RE.match(lines[0]) and not lines[0].strip().startswith("#")
                and len(lines[0].strip()) <= 40 and lines[0].strip()[:1].isupper()
                and not lines[0].rstrip().endswith((".", "?", "!", ",", ";", ":", "-"))
                and lines[1].strip()[:1].isupper()):
            blocks.append(Block("heading", clean_text(lines[0])))
            lines = lines[1:]
        for raw in lines:
            line = raw.strip()
            if line.startswith("#"):
                flush(); blocks.append(Block("heading", clean_text(line.lstrip("#"))))
            elif BULLET_RE.match(raw):
                flush(); blocks.append(Block("bullet", clean_text(line)))
            elif blocks and blocks[-1].kind == "bullet" and not buf and raw[:1].isspace():
                blocks[-1].content += " " + clean_text(line)           # wrapped bullet continuation
            else:
                buf.append(line)
        flush()
        # a short single-line paragraph without end punctuation is a heading
        if (len(lines) == 1 and not BULLET_RE.match(lines[0]) and blocks and blocks[-1].kind == "paragraph" and len(blocks[-1].content) <= 60
                and not blocks[-1].content.endswith((".", "?", "!", ",", ";", ":"))):
            blocks[-1].kind = "heading"
    return [b for b in blocks if not isinstance(b.content, str) or b.content.strip()]


def blocks_to_text(blocks: list[Block]) -> str:
    """Writable blocks -> the simple text format the planner reads (also good for a preview box)."""
    out = []
    for b in blocks:
        if b.kind == "heading":
            out.append(f"# {b.content}")
        elif b.kind == "bullet":
            item = b.content if BULLET_RE.match(b.content) else f"- {b.content}"
            if out and out[-1].startswith(("- ", "* ")) or (out and BULLET_RE.match(out[-1].split("\n")[-1])):
                out[-1] += "\n" + item                                  # keep a list together
                continue
            out.append(item)
        elif b.kind == "paragraph":
            out.append(b.content)
    return "\n\n".join(out)
