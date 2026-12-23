"""The main pipeline: a photo of someone's handwriting + a text -> notebook pages in that handwriting.

    photo.py   photo -> clean lines (ruled lines removed, straightened)
    lines.py   text -> lines for Eruku; which lines of the photo to copy; cleaning what Eruku wrote
    ballpoint.py  Eruku's own strokes in blue ballpoint ink, whole words on notebook pages
    trace.py, soft_pen.py, page.py   the earlier pens (tracing) and their pages, kept as a backup: --pen old / new

Run it with tools/my_handwriting.py. The website still uses the older code (ml/pipeline.py).
"""
