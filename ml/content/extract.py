"""One entry point for every kind of content the user can give.

    extract(text="...")              pasted text           (instant, no model)
    extract(path="notes.pdf")        digital PDF           (pdfplumber, no GPU)
                                     scanned PDF pages     (rendered -> PaddleOCR-VL)
    extract(path="page.jpg")         photo / screenshot    (PaddleOCR-VL)

Result: Extracted(blocks, source, pages, seconds, notes). Feed `blocks_to_text(ex.writable)`
to the v1 pipeline; tables/maths/diagrams stay in ex.blocks for v2-v4.
"""
from __future__ import annotations

import os
import time

from ml.content.blocks import Extracted, text_to_blocks

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
MAX_PDF_PAGES = 30          # free tier guard: a 300-page textbook would block the GPU for everyone
MAX_TEXT_CHARS = 20000      # ~8 notebook pages of handwriting


def render_pdf_pages(path: str, pages: list[int], dpi: int = 200):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(path)
    return [doc[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in pages]


def _load_image(path: str):
    from PIL import Image, ImageOps
    if path.lower().endswith(".heic"):
        from pillow_heif import register_heif_opener      # iPhone photos
        register_heif_opener()
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")    # phone photos come rotated
    s = 2400 / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def extract(text: str | None = None, path: str | None = None, ocr_pipeline=None) -> Extracted:
    t0 = time.time()
    if text is not None:
        notes = []
        if len(text) > MAX_TEXT_CHARS:
            notes.append(f"text cut to {MAX_TEXT_CHARS} characters")
            text = text[:MAX_TEXT_CHARS]
        if path is None:
            return Extracted(text_to_blocks(text), "text", 1, time.time() - t0, notes)
    if path is None:
        raise ValueError("give text= or path=")

    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8", errors="replace") as f:
            return extract(text=f.read())

    if ext == ".pdf":
        from ml.content.pdf_digital import extract_pdf_digital
        blocks, scanned, n, notes = extract_pdf_digital(path)
        if n > MAX_PDF_PAGES:
            raise ValueError(f"PDF has {n} pages; the limit is {MAX_PDF_PAGES}. Upload only the pages you need.")
        source = "pdf_digital"
        if scanned:
            from ml.content.ocr_vl import ocr_images
            ocr_blocks, ocr_notes = ocr_images(render_pdf_pages(path, scanned), ocr_pipeline)
            notes += [f"OCR used on page(s) {', '.join(str(i + 1) for i in scanned)}"] + ocr_notes
            source = "pdf_scanned" if len(scanned) == n else "pdf_mixed"
            if len(scanned) == n:
                blocks = ocr_blocks
            else:                                     # keep page order: rebuild page by page
                blocks = _merge_in_page_order(path, scanned, blocks, ocr_blocks, ocr_pipeline)
        return Extracted(blocks, source, n, time.time() - t0, notes)

    if ext in IMAGE_EXT:
        from ml.content.ocr_vl import ocr_images
        blocks, notes = ocr_images([_load_image(path)], ocr_pipeline)
        return Extracted(blocks, "image", 1, time.time() - t0, notes)

    raise ValueError(f"unsupported file type {ext}; use PDF, an image, or paste text")


def _merge_in_page_order(path, scanned, _digital_blocks, _ocr_blocks, ocr_pipeline):
    """Rare case (a PDF with both typed and scanned pages): redo it one page at a time so the
    order is right. Slower, but simple and correct."""
    import pdfplumber
    from ml.content.ocr_vl import ocr_images
    from ml.content.pdf_digital import extract_pdf_digital
    import tempfile
    out = []
    with pdfplumber.open(path) as pdf:
        n = len(pdf.pages)
    for i in range(n):
        if i in scanned:
            out += ocr_images(render_pdf_pages(path, [i]), ocr_pipeline)[0]
        else:
            import pypdf
            w = pypdf.PdfWriter(); w.add_page(pypdf.PdfReader(path).pages[i])
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                w.write(f); tmp = f.name
            out += extract_pdf_digital(tmp)[0]
            os.unlink(tmp)
    return out
