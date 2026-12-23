"""Localize review candidates in page coordinates. Never log recognized text."""
from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from .documents import _PDF_LOCK


def _runs(indices, gap):
    if len(indices):
        for group in np.split(indices, np.flatnonzero(np.diff(indices) > gap + 1) + 1):
            yield int(group[0]), int(group[-1]) + 1


def regions(mask, x=0, y=0, sx=1., sy=1.):
    """Split a high-response mask at gaps between lines and between fields."""
    result = []
    for top, bottom in _runs(np.flatnonzero(mask.sum(1) >= 3), 2):
        if bottom - top < 3:
            continue
        band = mask[top:bottom]
        for left, right in _runs(np.flatnonzero(band.sum(0) >= 2), 5):
            area = int(band[:, left:right].sum())
            if area < 32 or right-left < 4:
                continue
            result.append((area, x+round(left*sx), y+round(top*sy),
                           x+round(right*sx), y+round(bottom*sy)))
    return result


def _read(image, box):
    directory = os.getenv("FIELD_TESSDATA", "/opt/tessdata")
    if not (Path(directory)/"eng.traineddata").is_file():
        return ""
    left, top, right, bottom = box
    pad = max(12, min(48, (bottom-top)//2))
    x, y = max(0, left-pad), max(0, top-pad)
    crop = image.crop((x, y, min(image.width, right+pad), min(image.height, bottom+pad)))
    scale = min(2., 800/max(crop.size))
    crop = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))),
                       Image.Resampling.LANCZOS).convert("RGB")
    try:
        with _PDF_LOCK:
            pix = pymupdf.Pixmap(pymupdf.csRGB, *crop.size, crop.tobytes(), False)
            pdf = pix.pdfocr_tobytes(language="eng", tessdata=directory)
            with pymupdf.open(stream=pdf, filetype="pdf") as doc:
                page = doc[0]
                ax, ay = crop.width/page.rect.width/scale, crop.height/page.rect.height/scale
                words = [w[4] for w in page.get_text("words", sort=True)
                         if left <= x+(w[0]+w[2])*ax/2 <= right
                         and top <= y+(w[1]+w[3])*ay/2 <= bottom]
        text = " ".join(words).strip()[:100]
        return text if any(c.isalnum() for c in text) else ""
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase):
        logging.getLogger(__name__).warning("Field OCR unavailable. Showing image only.")
        return ""


def describe_fields(image, proposals):
    fields = []
    for _, left, top, right, bottom in sorted(proposals, reverse=True):
        x, y = max(0, left-3), max(0, top-3)
        r, b = min(image.width, right+3), min(image.height, bottom+3)
        area = (r-x)*(b-y)
        if r <= x or b <= y or area > image.width*image.height*.65:
            continue
        if any(max(0, min(r,f["x"]+f["width"])-max(x,f["x"])) *
               max(0, min(b,f["y"]+f["height"])-max(y,f["y"])) >
               .45 * min(area, f["width"]*f["height"]) for f in fields):
            continue
        crop = image.crop((x,y,r,b)).convert("RGB")
        crop.thumbnail((480,140))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        fields.append(dict(rank=len(fields)+1, x=x, y=y, width=r-x, height=b-y,
                           text=_read(image, (x,y,r,b)),
                           crop_base64=base64.b64encode(buf.getvalue()).decode("ascii")))
        if len(fields) == 3:
            break
    return fields


def compare_original(image, original):
    """Differences are visual changes only, independent of either network's score."""
    from PIL import ImageChops
    from .errors import DocumentError
    if image.size != original.size:
        raise DocumentError("reference_size", "Use an original with the same page dimensions and alignment.")
    channels = ImageChops.difference(image, original).split()
    diff = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
    mask = np.asarray(diff) > 28
    if mask.mean() > .15:
        raise DocumentError("reference_alignment", "Too much of the page differs. Check alignment and page order.")
    boxes = regions(mask)
    if len(boxes) > 60:
        raise DocumentError("reference_alignment", "Changes are scattered across the page. Use a matching original.")
    fields = describe_fields(image, boxes)
    for f in fields:
        x, y = f["x"], f["y"]
        box = (x,y,x+f["width"],y+f["height"])
        f["original_text"] = _read(original, box)
        before = original.crop(box)
        before.thumbnail((480,140))
        buf = io.BytesIO()
        before.save(buf, format="PNG")
        f["original_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
    return fields
