"""Core data types shared by every pipeline stage.

These types are the contract that lets v2 (tables), v3 (maths) and v4 (diagrams)
plug in without changing v1 code:
- a Line is a list of Runs (v3 adds "math" runs inside a line),
- a Block declares its height in ruled lines (v2/v4 blocks are taller than one line).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

RunKind = Literal["text", "math"]                       # "math" arrives in v3
BlockKind = Literal["heading", "paragraph", "bullet",    # v1
                    "table",                             # v2
                    "math",                              # v3
                    "diagram"]                           # v4


@dataclass
class Run:
    """A piece of one handwritten line."""
    kind: RunKind
    content: str


@dataclass
class Block:
    """A piece of the document produced by content extraction."""
    kind: BlockKind
    content: Any                      # str for text blocks; structured data for table/math/diagram
    height_in_lines: int = 1          # ruled lines this block occupies on the page


@dataclass
class PlannedLine:
    """One line of output after word wrapping, ready for generation."""
    runs: list[Run]
    indent_px: int = 0
    is_heading: bool = False
    block_index: int = 0              # which Block it came from

    @property
    def text(self) -> str:
        return "".join(r.content for r in self.runs if r.kind == "text")


@dataclass
class StyleLine:
    """One line cut out of the user's notebook pages."""
    id: str
    image_path: str
    transcription: str                # TrOCR read; internal only (Eruku does not need it)
    quality_score: float
    is_reference: bool = False        # True for the top 15-20 lines
    verdict: str = "good"             # good | weak | skip (from reference_check)
    width64: int = 0                  # width when scaled to 64 px tall
    page: str = ""                    # source page name
    gen_score: float | None = None    # how well Eruku writes FROM this line (lower = better):
                                      # broken pieces per letter + read-back errors on a test sentence


@dataclass
class StyleProfile:
    """Everything known about a user's handwriting. Built once at upload.
    All *_px values are at Eruku's 64-px line height."""
    user_id: str
    reference_lines: list[StyleLine]                 # top 15-20, used by reference selection
    all_line_ids: list[str] = field(default_factory=list)   # every line, kept for the future model
    avg_char_width_px: float = 0.0
    x_height_px: float = 0.0
    slant_deg: float = 0.0
    line_spacing_px: float = 0.0
    margin_left_px: float = 0.0       # unused; see margin_left_frac
    word_gap_px: float = 0.0
    margin_left_frac: float = 0.0     # left margin as a fraction of page width
    missing_chars: str = ""           # characters never seen in the uploaded pages
    fingerprint: Any = None           # filled by the future multi-reference model; unused in v1
    own_pieces_per_letter: float | None = None   # how joined-up the writer's OWN lines are (ink pieces
                                      # per letter); a generated line clearly above this = broken strokes
