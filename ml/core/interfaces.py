"""The single entry point the rest of the pipeline uses to write one line.

v1:     pick the best reference line -> Eruku -> TrOCR quality check (retry on failure)
future: multi-reference model reading profile.fingerprint, same signature.

Nothing outside ml/generate/ should call Eruku directly; that is what makes
the model swappable later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from .types import StyleProfile


@dataclass
class GeneratedLine:
    image: Image.Image
    text: str
    reference_id: str | None      # which reference was used (None for the future model)
    cer: float                    # character error rate from the TrOCR read-back
    attempts: int                 # 1 = first try succeeded


class LineGenerator(Protocol):
    def generate_line(self, text: str, profile: StyleProfile,
                      avoid_reference_ids: tuple[str, ...] = ()) -> GeneratedLine:
        """Write `text` (one notebook line, ~6-12 words) in the user's handwriting."""
        ...
