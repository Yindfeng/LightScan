from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os
import threading
from tempfile import NamedTemporaryFile

import psutil
from PIL import Image

from .enhance import process
from .geometry import analyze
from .sources import discover, inspect, read_rgb, InputError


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


def import_job(paths, control):
    pages, errors, inputs = [], [], set()
    for path in discover(paths):
        control.check()
        inputs.add(path.resolve())
        try:
            pages.extend(inspect(path, control.check))
        except Cancelled:
            raise
        except Exception as exc:
            msg = str(exc) if isinstance(exc, InputError) else "无法读取，文件可能损坏或无访问权限。"
            errors.append(f"{path.name}　{msg}")
    return pages, errors, inputs


@dataclass
class PreviewData:
    raw: Path
    result: Path
    thumb: Path
    geom: object
    pixels: tuple[int, int]


def save_jpeg(image, path, quality):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
    try:
        image.save(scratch, format="JPEG", quality=quality)
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def preview_job(page, cache, control, geom=None, full=False):
    control.check()
    token = sha256(repr((page.scan_key(), full)).encode()).hexdigest()[:32]
    src = cache/f"{page.uid}-{page.settings.dpi if full else 'view'}.jpg"
    out, thumb = cache/f"{token}.jpg", cache/f"{token}-thumb.jpg"
    rgb = read_rgb(page.source, None if full else 1500, dpi=page.settings.dpi if full else 150)
    control.check()
    if geom is None:
        geom = analyze(rgb, page)
    processed = process(rgb, page, geom)
    control.check()
    if not src.exists():
        save_jpeg(Image.fromarray(rgb), src, 94)
    im = Image.fromarray(processed)
    save_jpeg(im, out, 94)
    size = im.size
    im.thumbnail((68, 78))
    save_jpeg(im, thumb, 85)
    return PreviewData(src, out, thumb, geom, size)

