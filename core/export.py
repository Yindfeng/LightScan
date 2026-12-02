from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pymupdf as pdf
from PIL import Image

from .errors import DocumentError
from .enhance import process
from .scanning import analyze
from .model import placement
from .sources import PDF_LOCK, read_rgb, verify

KINDS = ("合并 PDF", "逐页 PDF", "JPG 图片", "PNG 图片")
PRESETS = {"高清打印": (300, 94), "日常办公": (200, 86), "小体积提交": (150, 72)}
PT = 72/25.4


class ExportError(DocumentError):
    pass


def destinations(base, count, kind):
    base = Path(base)
    ext = {KINDS[0]: ".pdf", KINDS[1]: ".pdf", KINDS[2]: ".jpg", KINDS[3]: ".png"}[kind]
    stem = base.stem if base.suffix.lower() == ext else base.name
    if kind == KINDS[0]:
        return [base.parent/f"{stem}{ext}"]
    return [base.parent/f"{stem}-{i+1:03d}{ext}" for i in range(count)]


def fingerprint(path):
    try:
        st = path.stat()
        return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size
    except FileNotFoundError:
        return None


def guard(paths, sources):
    source_paths = {(s if isinstance(s, Path) else s.path).resolve() for s in sources}
    inodes = {f[:2] for p in source_paths if (f := fingerprint(p))}
    for path in paths:
        f = fingerprint(path)
        if path.resolve() in source_paths or (f and f[:2] in inodes):
            raise ExportError("该名称属于已导入的源文件，请更改导出名称。")


def commit(staged, paths, expected, tmp):
    written, backups = [], {}
    try:
        for i, (src, dst) in enumerate(zip(staged, paths)):
            if fingerprint(dst) != expected[dst]:
                raise ExportError("目标文件在确认后发生变化，请重新选择名称。")
            if expected[dst] is None:
                # Windows rename fails if another process created the name meanwhile.
                os.rename(src, dst)
            else:
                backup = tmp/f"backup-{i}"
                shutil.copy2(dst, backup)
                backups[dst] = backup
                os.replace(src, dst)
            written.append(dst)
    except BaseException:
        for dst in reversed(written):
            if dst in backups:
                os.replace(backups[dst], dst)
            else:
                dst.unlink(missing_ok=True)
        raise


def native_pdf(page, path):
    with PDF_LOCK, pdf.open(page.source.path) as src, pdf.open() as sheet, pdf.open() as out:
        sheet.insert_pdf(src, from_page=page.source.index, to_page=page.source.index)
        sheet.bake()
        p = sheet[0]
        p.set_rotation((p.rotation + 90*page.rotation) % 360)
        p.remove_rotation()
        (w, h), (x, y, iw, ih) = placement(page, p.rect.width/p.rect.height)
        dest = out.new_page(width=w*PT, height=h*PT)
        if p.get_contents():
            dest.show_pdf_page(pdf.Rect(x*PT, y*PT, (x+iw)*PT, (y+ih)*PT), sheet, 0)
        out.save(path, garbage=3, deflate=True)


def raster_page(im, page, path, kind, dpi, quality):
    aspect = im.width/im.height
    (w, h), (x, y, iw, ih) = placement(page, aspect)
    pixels = lambda mm: max(1, round(mm*dpi/25.4))
    width, height = pixels(w), pixels(h)
    if max(width, height) > 32000 or width*height > 90_000_000:
        raise ExportError("输出尺寸过大，请降低 DPI 或缩小自定义纸张。")
    if kind in KINDS[:2]:
        import io
        im.thumbnail((pixels(iw), pixels(ih)), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        im.save(stream, "JPEG", quality=quality, optimize=True, subsampling=0 if quality >= 90 else 2)
        with PDF_LOCK, pdf.open() as doc:
            target = doc.new_page(width=w*PT, height=h*PT)
            target.insert_image(pdf.Rect(x*PT, y*PT, (x+iw)*PT, (y+ih)*PT), stream=stream.getvalue())
            doc.save(path)
    else:
        canvas = Image.new("RGB", (width, height), "white")
        fitted = im.resize((pixels(iw), pixels(ih)), Image.Resampling.LANCZOS)
        canvas.paste(fitted, ((width-fitted.width)//2, (height-fitted.height)//2))
        if kind == KINDS[3]:
            canvas.save(path, "PNG", dpi=(dpi, dpi))
        else:
            # Match the PDF encoder: high-quality colored writing should not
            # lose chroma detail to JPEG's default 4:2:0 subsampling.
            canvas.save(path, "JPEG", dpi=(dpi, dpi), quality=quality,
                        subsampling=0 if quality >= 90 else 2, optimize=True)


def merge(files, path, checkpoint):
    # Flush batches to disk so the final PDF does not retain hundreds of photo streams in RAM.
    path.unlink(missing_ok=True)
    for start in range(0, len(files), 12):
        checkpoint()
        with PDF_LOCK, (pdf.open(path) if start else pdf.open()) as dest:
            for leaf in files[start:start+12]:
                with pdf.open(leaf) as part:
                    dest.insert_pdf(part)
            if start:
                dest.saveIncr()
            else:
                dest.save(path, deflate=True)


def export(pages, base, kind, expected, protected_sources, geoms=None, preset=None, target_mb=0,
           checkpoint=lambda: None, progress=lambda i, n, msg: None):
    if not pages:
        raise ExportError("没有可导出的页面。")
    paths = destinations(base, len(pages), kind)
    guard(paths, protected_sources)
    geoms = dict(geoms or {})
    limit = int(target_mb*1_000_000) if kind == KINDS[0] else 0
    with tempfile.TemporaryDirectory(prefix=".lightscan-", dir=paths[0].parent) as folder:
        tmp = Path(folder)
        staged = [tmp/f"page-{i}{p.suffix}" for i, p in enumerate(paths)]
        leaves = [tmp/f"leaf-{i}.pdf" for i in range(len(pages))] if kind == KINDS[0] else staged
        result = tmp/"merged.pdf"
        best = tmp/"best.pdf"

        def attempt(dpi_cap, quality_drop):
            for i, page in enumerate(pages):
                checkpoint()
                verify(page.source)
                progress(i, len(pages), "正在适配目标体积" if dpi_cap or quality_drop else "正在生成页面")
                dpi, quality = PRESETS[preset] if preset else (page.settings.dpi, page.settings.quality)
                if dpi_cap:
                    dpi = min(dpi_cap, dpi)
                quality = max(min(quality, 65), quality-quality_drop)
                if page.native and kind in KINDS[:2]:
                    if not leaves[i].exists():
                        native_pdf(page, leaves[i])
                    continue
                cache = tmp/f"scan-{i}.png"
                if cache.exists():
                    with Image.open(cache) as saved:
                        raster_page(saved, page, leaves[i], kind, dpi, quality)
                    continue
                if page.uid not in geoms:
                    geoms[page.uid] = analyze(read_rgb(page.source, 1500), page)
                rgb = read_rgb(page.source, dpi=dpi)
                out = process(rgb, page, geoms[page.uid])
                del rgb
                im = Image.fromarray(out)
                if limit:
                    im.save(cache, compress_level=1)
                raster_page(im, page, leaves[i], kind, dpi, quality)
                del out, im
            if kind == KINDS[0]:
                merge(leaves, result, checkpoint)
                return result.stat().st_size
            return 0

        actual = attempt(None, 0)
        if limit and actual > limit:
            initial_dpi = max(PRESETS[preset][0] if preset else p.settings.dpi for p in pages)
            success = False
            for cap in [None] + [v for v in (300, 200, 150) if v < initial_dpi]:
                floor_size = attempt(cap, 35)
                if floor_size > limit:
                    continue
                shutil.copyfile(result, best)
                lo, hi = 0, 35
                while hi-lo > 1:
                    mid = (lo+hi)//2
                    if attempt(cap, mid) <= limit:
                        hi = mid
                        shutil.copyfile(result, best)
                    else:
                        lo = mid
                os.replace(best, result)
                success = True
                break
            if not success:
                raise ExportError(f"在最低 150 DPI、JPEG 品质 65 的限制内仍超过 {target_mb:g} MB。请提高上限或拆分文档。")
        checkpoint()
        guard(paths, protected_sources)
        commit([result] if kind == KINDS[0] else staged, paths, expected, tmp)
    progress(len(pages), len(pages), "已导出")
    return paths

