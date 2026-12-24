"""What the photo says, read by Qwen3-VL: it sees the whole page, so it mistakes far fewer words than TrOCR,
which sees one line at a time (test of 3 photos, 170 words: 1 wrong word instead of 26).

Eruku needs the words of every single line picture. Qwen gives only text, so each of its lines is given to the
line picture that TrOCR read nearly the same. A line without a safe partner keeps TrOCR's words.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from PIL import Image

MODEL = "Qwen/Qwen3-VL-4B-Instruct"         # Apache 2.0; needs transformers 4.57, Eruku needs 4.46: own container
PIXELS = 1_200_000                          # every photo is brought to this size; much more does not fit on a T4
ALIKE = .6                                  # how alike two readings of the same line are at least, 1 = the same
LONGER = 1.4                                # and how much longer one may be: two lines read as one do not count

PROMPT = """Copy the handwritten text in this photo exactly as it is written.
- One line of your answer for each handwritten line, in the same order.
- Copy letter by letter. Do not correct spelling, grammar, capital letters or punctuation.
- Leave out printed text such as Page or Date.
- Answer with the copied text only."""


class PageReader:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(MODEL)
        # float16: a T4 reads a photo in 6 s, with bfloat16 in 50 s, and the words are the same
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float16,
                                                                     device_map={"": 0}).eval()

    def read(self, photo: Image.Image) -> list[str]:
        """The written lines of the whole photo, top to bottom."""
        k = (PIXELS / (photo.width * photo.height)) ** .5
        im = photo.convert("RGB").resize((round(photo.width * k), round(photo.height * k)), Image.LANCZOS)
        ask = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
        given = self.proc.apply_chat_template(ask, tokenize=True, add_generation_prompt=True, return_dict=True,
                                              return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**given, max_new_tokens=1500, do_sample=False)
        text = self.proc.batch_decode(out[:, given["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return [ln.strip() for ln in text.split("\n") if ln.strip()]


def _alike(a: str, b: str) -> float:
    """0 = surely not the same line."""
    a, b = (re.sub(r"[^a-z0-9]", "", s.lower()) for s in (a, b))
    if not a or not b or max(len(a), len(b)) > LONGER * min(len(a), len(b)):
        return 0.0
    r = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return r if r >= ALIKE else 0.0


def better_words(says: list[str], page: list[str]) -> tuple[list[str], list[int]]:
    """(the words of every line picture, numbers of the lines that keep TrOCR's words)"""
    found = match(says, page)
    return [q or s for q, s in zip(found, says)], [i for i, q in enumerate(found) if q is None]


def match(says: list[str], page: list[str]) -> list[str | None]:
    """says = TrOCR's words of every line picture, page = Qwen's lines -> Qwen's words of every line picture,
    None where no line fits. The order from top to bottom is kept."""
    n, m = len(says), len(page)
    fit = [[_alike(s, p) for p in page] for s in says]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]          # best[i][j]: from line picture i and Qwen's line j on
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            both = fit[i][j] + best[i + 1][j + 1] if fit[i][j] else 0.0
            best[i][j] = max(both, best[i + 1][j], best[i][j + 1])
    out: list[str | None] = [None] * n
    i = j = 0
    while i < n and j < m:
        if fit[i][j] and best[i][j] == fit[i][j] + best[i + 1][j + 1]:
            out[i] = page[j]
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out
