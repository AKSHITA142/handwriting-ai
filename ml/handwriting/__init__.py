"""The main pipeline: a photo of someone's handwriting + a text -> notebook pages in that handwriting.

    photo.py   photo -> clean lines (ruled lines removed, straightened)
    lines.py   text -> lines for Eruku; which lines of the photo to copy; cleaning what Eruku wrote
    choose.py  recommends the best sample, so that nobody has to choose
    writer.py  Eruku writes the lines; a failed line is written again
    ballpoint.py  Eruku's own strokes in blue ballpoint ink, whole words on notebook pages
    learn.py, document.py   for the website: photos -> samples; text with headings and bullets -> pages
    trace.py, soft_pen.py, page.py   the earlier pens (tracing) and their pages, kept as a backup: --pen old / new

Run it with tools/my_handwriting.py. The website uses it too (server/worker.py); the older
pipeline (ml/pipeline.py) can be switched back on with HANDWRITING_PIPELINE, see server/limits.py.
"""
