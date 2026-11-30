from __future__ import annotations

import math
import re
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image, ImageOps

from .errors import DocumentError
from .model import Source

FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".pdf"}
MAX_PIXELS = 55_000_000
# MuPDF is serialized even when independent pages are previewed in parallel.
PDF_LOCK = threading.RLock()
pdf.TOOLS.mupdf_display_errors(False)
pdf.TOOLS.mupdf_display_warnings(False)
cv2.setNumThreads(1)


class InputError(DocumentError):
    pass


def natural(value):
    return tuple((1, int(t)) if t.isdigit() else (0, t.casefold()) for t in re.split(r"(\d+)", str(value)))


def stamp(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def verify(source):
    if (source.original is not None and stamp(source.original) != source.original_stamp) or stamp(source.path) != source.stamp:
        raise InputError("源文件已变化，请重新导入。")


def check_size(w, h):
    if min(w, h) < 1 or w*h > MAX_PIXELS or max(w, h) > 32000:
        raise InputError("尺寸超过安全处理范围（5500 万像素，单边 32000 像素）。")


def discover(paths, extra_formats=()):
    formats = FORMATS.union(extra_formats)
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted((f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in formats), key=natural)
        else:
            yield p


def pdf_kind(page):
    marks = page.get_bboxlog()
    if any(t in {"fill-text", "stroke-text"} for t, *_ in marks):
        return "native"
    if any(t == "fill-image" for t, *_ in marks):
        # Mixed image / vector documents retain the vector layer.
        vectors = [b for t, b, *_ in marks if t in {"stroke-path", "fill-path"}]
        if not any(pdf.Rect(b).get_area() < .9*page.rect.get_area() for b in vectors):
            return "scan"
    return "native"


def inspect(path, checkpoint=lambda: None):
    path = path.resolve(strict=True)
    sig = stamp(path)
    date = path.stat().st_mtime
    if path.suffix.lower() == ".pdf":
        results = []
        with PDF_LOCK, pdf.open(path) as doc:
            if doc.needs_pass:
                raise InputError("PDF 受密码保护，请导入已解锁的副本。")
            for i, page in enumerate(doc):
                checkpoint()
                w, h = page.rect.width, page.rect.height
                results.append(Source(path, i, pdf_kind(page), (round(w), round(h)), (w*25.4/72, h*25.4/72), date, sig))
        return results
    if path.suffix.lower() not in FORMATS:
        raise InputError("不支持此格式。")
    results = []
    with Image.open(path) as im:
        for i in range(getattr(im, "n_frames", 1)):
            checkpoint()
            im.seek(i)
            w, h = im.size
            check_size(w, h)
            orientation = 1
            try:
                exif = im.getexif()
                orientation = exif.get(274, 1)
                date_text = exif.get(36867) or exif.get_ifd(34665).get(36867) or exif.get(306)
                if date_text:
                    date = datetime.strptime(date_text, "%Y:%m:%d %H:%M:%S").timestamp()
            except (ValueError, TypeError, OSError, OverflowError, SyntaxError, ZeroDivisionError):
                pass
            try:
                dx, dy = map(float, im.info.get("dpi", (300, 300)))
                dx = dx if 36 <= dx <= 2400 else 300
                dy = dy if 36 <= dy <= 2400 else 300
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                dx = dy = 300
            if orientation in (5, 6, 7, 8):
                w, h, dx, dy = h, w, dy, dx
            results.append(Source(path, i, "image", (w, h), (w*25.4/dx, h*25.4/dy), date, sig))
    return results


def read_rgb(source, limit=None, dpi=300):
    verify(source)
    if source.kind != "image":
        with PDF_LOCK, pdf.open(source.path) as doc:
            page = doc[source.index]
            rect = page.rect
            scale = limit / max(rect.width, rect.height) if limit else dpi/72
            if not limit:
                check_size(math.ceil(rect.width*scale), math.ceil(rect.height*scale))
            pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB, alpha=False)
            return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
    with Image.open(source.path) as im:
        im.seek(source.index)
        check_size(*im.size)
        if limit:
            im.draft("RGB", (limit, limit))
        pic = ImageOps.exif_transpose(im)
        if limit:
            pic.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        if "A" in pic.getbands() or "transparency" in pic.info:
            rgba = pic.convert("RGBA")
            base = Image.new("RGB", pic.size, "white")
            base.paste(rgba, mask=rgba.getchannel("A"))
            pic = base
        return np.asarray(pic.convert("RGB")).copy()

