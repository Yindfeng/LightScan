from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import os
import threading
from tempfile import NamedTemporaryFile
from uuid import uuid4

import psutil
from PIL import Image

from .conversion import convert, WORD
from .errors import describe_error
from .enhance import process
from .scanning import analyze
from .sources import discover, inspect, read_rgb, InputError, stamp


class Cancelled(Exception):
    pass


class Control:
    def __init__(self):
        self.cancel = threading.Event()
        self.paused = threading.Event()

    def check(self):
        while self.paused.is_set() and not self.cancel.is_set():
            self.cancel.wait(.15)
        if self.cancel.is_set():
            raise Cancelled()


def concurrency():
    return max(1, min(3, (os.cpu_count() or 2)//2, psutil.virtual_memory().available//(1100*1024**2)))


def import_job(paths, control, cache=None):
    pages, errors, inputs = [], [], set()
    for path in discover(paths, (".doc", ".docx") if cache is not None else ()):
        control.check()
        try:
            path = path.resolve()
            inputs.add(path)
            if path.suffix.lower() in {".doc", ".docx"} and cache is not None:
                before = stamp(path)
                rendered = Path(cache)/(uuid4().hex + ".pdf")
                try:
                    convert(path, rendered, WORD, None, inputs, control.check, lambda *_: None)
                    rendered_pages = inspect(rendered, control.check)
                    if stamp(path) != before:
                        raise InputError("源文件已变化，请重新导入。")
                    pages.extend(replace(s, original=path, original_stamp=before,
                                         taken=path.stat().st_mtime) for s in rendered_pages)
                except BaseException:
                    rendered.unlink(missing_ok=True)
                    raise
            else:
                pages.extend(inspect(path, control.check))
        except Cancelled:
            raise
        except Exception as exc:
            msg = describe_error(exc, "导入")
            errors.append(f"{path.name}　{msg}")
    return pages, errors, inputs


@dataclass
class PreviewData:
    raw: Path
    result: Path
    thumb: Path
    geom: object
    pixels: tuple[int, int]


def save_image(image, path, image_format, **options):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
    try:
        image.save(scratch, format=image_format, **options)
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def preview_job(page, cache, control, geom=None, full=False):
    control.check()
    token = sha256(repr((page.scan_key(), full)).encode()).hexdigest()[:32]
    src = cache/f"{page.uid}-{page.settings.dpi if full else 'view'}.png"
    out, thumb = cache/f"{token}.png", cache/f"{token}-thumb.jpg"
    rgb = read_rgb(page.source, None if full else 1500, dpi=page.settings.dpi if full else 150)
    control.check()
    if geom is None:
        geom = analyze(rgb, page)
    processed = process(rgb, page, geom)
    control.check()
    if not src.exists():
        save_image(Image.fromarray(rgb), src, "PNG", compress_level=3)
    im = Image.fromarray(processed)
    # The canvas (including 100% detail view) must show the processed pixels,
    # without JPEG ringing or color subsampling around letters and pen strokes.
    save_image(im, out, "PNG", compress_level=3)
    size = im.size
    im.thumbnail((68, 78))
    save_image(im, thumb, "JPEG", quality=85)
    return PreviewData(src, out, thumb, geom, size)

