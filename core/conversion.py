"""Isolated offline document conversions. Only page counts/status cross the worker boundary."""
from pathlib import Path
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile
from xml.etree import ElementTree
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

import psutil

from .errors import describe_error
from .export import ExportError, commit, fingerprint, guard

WORD = "Word 转 PDF"
PDF = "PDF 转 Word"
EDITABLE = "可编辑文字（扫描页附 OCR）"
FACSIMILE = "保留页面外观"
ASSETS = Path(__file__).resolve().parents[1]/"assets"


def _ocr_ascii_path(folder):
    """Tesseract's Windows file opener needs an ASCII spelling of the path."""
    path = str(folder)
    if path.isascii():
        return path
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    short_path = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    short_path.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    short_path.restype = wintypes.DWORD
    size = short_path(path, None, 0)
    if size:
        buffer = ctypes.create_unicode_buffer(size)
        written = short_path(path, buffer, size)
        if 0 < written < size and buffer.value.isascii():
            return buffer.value
    return None


@contextmanager
def ocr_tessdata():
    """Keep only OCR weights in a private ASCII directory when Windows needs it."""
    source = (ASSETS/"tessdata").resolve()
    weights = ("chi_sim.traineddata", "eng.traineddata")
    if not all((source/name).is_file() for name in weights):
        raise ExportError("本机文字识别模型不完整，请重新安装 LightScan。")
    direct = str(source) if os.name != "nt" else _ocr_ascii_path(source)
    if direct is not None:
        yield direct
        return
    # Short names can be disabled, including for a Chinese user's TEMP folder.
    # Never change the process-wide environment or current directory for OCR.
    roots = [Path(gettempdir())]
    for key in ("SystemRoot", "WINDIR"):
        if os.environ.get(key):
            roots.append(Path(os.environ[key])/"Temp")
    if os.environ.get("PROGRAMDATA"):
        roots.append(Path(os.environ["PROGRAMDATA"]))
    temporary = None
    for root in dict.fromkeys(roots):
        usable = _ocr_ascii_path(root)
        if usable is None or not root.is_dir():
            continue
        try:
            temporary = TemporaryDirectory(prefix="lightscan-ocr-", dir=usable)
            break
        except OSError:
            continue
    if temporary is None:
        raise ExportError("文字识别需要一个可写的英文临时目录，请检查 Windows 临时目录权限。")
    with temporary as folder:
        for name in weights:
            shutil.copyfile(source/name, Path(folder)/name)
        yield folder


def write_status(folder, name, state):
    scratch = folder/(name+".tmp")
    scratch.write_text(json.dumps(state, ensure_ascii=False), encoding="utf8")
    for attempt in range(6):
        try:
            os.replace(scratch, folder/name)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.02)


def read_status(folder, name):
    try:
        return json.loads((folder/name).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}


def office_renderer():
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"Word.Application\CLSID"):
            return "word"
    except OSError:
        pass
    for executable in ("soffice.com", "soffice.exe"):
        paths = [shutil.which(executable)]
        for key in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
            if os.environ.get(key):
                paths.append(Path(os.environ[key])/"LibreOffice"/"program"/executable)
        for path in paths:
            if path and Path(path).is_file():
                return str(path)
    raise ExportError("Word 转 PDF 需要本机桌面版 Microsoft Word 或 LibreOffice Writer。请安装任一软件后再转换。")


def word_pdf(source, output, folder):
    # External document parts can trigger Office to fetch a template or image
    # during open. Ordinary clickable hyperlinks do not load during rendering.
    if source.suffix.lower() == ".docx":
        with ZipFile(source) as parts:
            for item in parts.namelist():
                if item.endswith(".rels"):
                    for rel in ElementTree.fromstring(parts.read(item)):
                        if rel.get("TargetMode") == "External" and not rel.get("Type", "").endswith("/hyperlink"):
                            raise ExportError("文档含外部链接图片、模板或其他资源。请在 Word 中将资源嵌入副本，再离线转换。")
    renderer = office_renderer()
    # Office can reject valid files with long absolute names even when Python
    # and Explorer can read them. Keep the copy inside the private transaction.
    if len(str(source)) >= 218:
        local_source = folder/("input" + source.suffix.lower())
        shutil.copy2(source, local_source)
        if os.name == "nt":
            try:
                zone = Path(str(source)+":Zone.Identifier").read_bytes()
            except FileNotFoundError:
                pass
            else:
                Path(str(local_source)+":Zone.Identifier").write_bytes(zone)
        source = local_source
    if renderer != "word":
        # Isolate settings, recovery files, and macro policy from any open office session.
        profile = folder/"lo-profile"
        user = profile/"user"
        user.mkdir(parents=True)
        (user/"registrymodifications.xcu").write_text(
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item>'
            '<item oor:path="/org.openoffice.Office.Writer/Content/Update">'
            '<prop oor:name="Link" oor:op="fuse"><value>0</value></prop></item></oor:items>', encoding="utf8")
        result_dir = folder/"render"
        result_dir.mkdir()
        proc = subprocess.run([renderer, "-env:UserInstallation="+profile.as_uri(), "--headless",
                               "--norestore", "--nodefault", "--convert-to", "pdf:writer_pdf_Export",
                               "--outdir", str(result_dir), str(source)], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        made = result_dir/(source.stem+".pdf")
        if proc.returncode or not made.is_file():
            raise ExportError("LibreOffice 无法打开或转换这份 Word 文件，请检查文件是否损坏或加密。")
        os.replace(made, output)
        return

    import pythoncom
    import win32com.client
    import win32process
    pythoncom.CoInitialize()
    app = document = None
    original_options = {}
    try:
        existing = set(psutil.pids())
        app = win32com.client.DispatchEx("Word.Application")
        app.Visible = False
        app.DisplayAlerts = 0
        app.AutomationSecurity = 3
        # A private COM instance is essential: never close the user's existing Word.
        blank = app.Documents.Add(Visible=False)
        _, pid = win32process.GetWindowThreadProcessId(blank.Windows(1).Hwnd)
        blank.Close(0)
        if pid in existing:
            app = None
            raise ExportError("未能创建独立的 Word 转换进程。请稍后重试。")
        owner = psutil.Process(pid)
        write_status(folder, "office.json", {"pid": pid, "born": owner.create_time()})
        for name in ("UpdateLinksAtOpen", "UpdateLinksAtPrint", "UpdateFieldsAtPrint"):
            original_options[name] = getattr(app.Options, name)
            setattr(app.Options, name, False)
        document = app.Documents.Open(str(source), ConfirmConversions=False, ReadOnly=True,
                                      AddToRecentFiles=False, PasswordDocument="LightScanLockedDocument",
                                      PasswordTemplate="LightScanLockedDocument", Visible=False,
                                      OpenAndRepair=False, NoEncodingDialog=True)
        write_status(folder, "progress.json", {"i": 1, "n": 2, "msg": "正在按 Word 版式生成 PDF"})
        document.ExportAsFixedFormat(str(output), 17, OpenAfterExport=False)
    finally:
        try:
            if document is not None:
                document.Close(0)
        finally:
            try:
                if app is not None:
                    for name, value in original_options.items():
                        setattr(app.Options, name, value)
                    app.Quit(0)
            finally:
                pythoncom.CoUninitialize()


def word_page_scale(rect):
    # Some scanners use image pixels as PDF points, producing metre-wide sheets.
    # For sheets beyond Word's 22-inch limit, fit the long edge to A4.
    longest = max(rect.width, rect.height)
    return (297 * 72 / 25.4) / longest if longest > 1584 else 1.


def picture_paragraph(paragraph):
    from docx.shared import Pt
    fmt = paragraph.paragraph_format
    fmt.space_before = fmt.space_after = Pt(0)
    fmt.line_spacing = Pt(1)
    fmt.keep_with_next = fmt.keep_together = fmt.widow_control = False
    return paragraph


def place_picture(paragraph, data, rect):
    from pdf2docx.common.docx import add_floating_picture_pt
    add_floating_picture_pt(paragraph, io.BytesIO(data), rect.x0, rect.y0, rect.width, rect.height)
    anchor = paragraph.runs[-1]._r.xpath(".//wp:anchor")[0]
    anchor.set("layoutInCell", "0")
    anchor.set("behindDoc", "1")


def full_page_jpeg(page):
    """Reuse the original bytes only for an ordinary, opaque, single JPEG draw."""
    from PIL import Image
    if page.rotation or page.cropbox != page.mediabox or page.annot_xrefs():
        return None
    images = page.get_images()
    if len(images) != 1:
        return None
    xref, mask, width, height, bits, space, _, name, encoding = images[0][:9]
    if mask or bits != 8 or space not in {"DeviceRGB", "DeviceGray"} or encoding != "DCTDecode":
        return None
    # An image bbox alone cannot reveal a PDF clipping path, blend mode, color-key
    # mask or flipped image. Accept exactly q, one matrix, one image draw, and Q.
    number = rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s+"
    pattern = rb"\s*q\s+(?:" + number + rb"){6}cm\s*/" + re.escape(name.encode("ascii", "replace")) + rb"\s+Do\s+Q\s*"
    if not re.fullmatch(pattern, page.read_contents()):
        return None
    placements = page.get_image_info()
    target = (page.rect.width, 0, 0, page.rect.height, 0, 0)
    if len(placements) != 1 or max(abs(a-b) for a, b in zip(placements[0]["transform"], target)) > .005:
        return None
    doc = page.parent
    allowed = {"Type", "Subtype", "ColorSpace", "Filter", "BitsPerComponent", "Width", "Height", "Length", "Interpolate"}
    if set(doc.xref_get_keys(xref)) - allowed or doc.xref_get_key(xref, "Filter") != ("name", "/DCTDecode"):
        return None
    data = doc.xref_stream_raw(xref)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if (image.format == "JPEG" and image.size == (width, height) and image.mode in {"RGB", "L"}
                    and image.getexif().get(274, 1) == 1 and not image.info.get("icc_profile")):
                return data
    except (OSError, ValueError, Image.DecompressionBombError):
        pass
    return None


def insert_facsimile(document, page):
    import pymupdf as pdf
    from docx.enum.section import WD_SECTION
    from docx.shared import Pt
    section = document.add_section(WD_SECTION.NEW_PAGE) if document.paragraphs or document.tables else document.sections[0]
    scale = word_page_scale(page.rect)
    section.page_width, section.page_height = Pt(page.rect.width * scale), Pt(page.rect.height * scale)
    section.left_margin = section.right_margin = Pt(0)
    section.top_margin = section.bottom_margin = Pt(0)
    section.header_distance = section.footer_distance = Pt(0)
    paragraph = picture_paragraph(document.add_paragraph())
    data = full_page_jpeg(page)
    if data is None:
        pix = page.get_pixmap(matrix=pdf_matrix(page, 180), alpha=False)
        data = pix.tobytes("jpeg", jpg_quality=94)
    rect = pdf.Rect(0, 0, section.page_width.pt, section.page_height.pt)
    place_picture(paragraph, data, rect)


def normalized_page(source, index, result):
    """Copy the visible crop onto a zero-origin, unrotated, Word-sized sheet."""
    import pymupdf as pdf
    with pdf.open() as single:
        single.insert_pdf(source, from_page=index, to_page=index)
        single.bake()
        original = single[0]
        rect = original.rect
        scale = word_page_scale(rect)
        page = result.new_page(width=rect.width * scale, height=rect.height * scale)
        rotation = original.rotation
        original.set_rotation(0)
        page.show_pdf_page(page.rect, single, 0, rotate=-rotation)
    return page


def remove_pdf_layer(page, *, pictures):
    """Change only a disposable page copy, keeping line art and PDF clipping paths."""
    import pymupdf as pdf
    page.add_redact_annot(page.rect, fill=False, cross_out=False)
    page.apply_redactions(
        images=pdf.PDF_REDACT_IMAGE_REMOVE if pictures else pdf.PDF_REDACT_IMAGE_NONE,
        graphics=pdf.PDF_REDACT_LINE_ART_NONE,
        text=pdf.PDF_REDACT_TEXT_NONE if pictures else pdf.PDF_REDACT_TEXT_REMOVE,
    )


def picture_regions(page):
    import pymupdf as pdf
    # A PDF may reuse a single xref at many positions, including in nested forms.
    # Keep every visible occurrence. Composite overlapping placements only once.
    regions = []
    for image in page.get_image_info():
        rect = pdf.Rect(image["bbox"]) & page.rect
        if rect.is_empty:
            continue
        while any(rect.intersects(other) for other in regions):
            other = next(other for other in regions if rect.intersects(other))
            regions.remove(other)
            rect |= other
        regions.append(rect)
    return regions


def native_word_page(document, source, index):
    import pymupdf as pdf
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph
    from pdf2docx import Converter

    with pdf.open() as normalized, pdf.open() as artwork:
        page = normalized_page(source, index, normalized)
        regions = picture_regions(page)
        if regions:
            artwork.insert_pdf(normalized)
            art_page = artwork[0]
            remove_pdf_layer(art_page, pictures=False)
            display = art_page.get_displaylist()
            remove_pdf_layer(page, pictures=True)

        # Reconstruct editable paragraphs and tables from the PDF. No photograph
        # is placed into a Word text line or a fixed-height table cell.
        body = document._element.body
        before = len(body) - 1  # final body-level sectPr stays last
        cvt = Converter(stream=normalized.tobytes(garbage=3, deflate=True))
        try:
            cvt.parse(**dict(cvt.default_settings, ignore_page_error=False, raw_exceptions=True))
            cvt.pages[0].make_docx(document)
        finally:
            cvt.close()

        if regions:
            first = body[before]
            if first.tag == qn("w:p") and first.xpath("./w:pPr/w:sectPr"):
                first = first.getnext()  # section break belongs to the preceding page
            if first.tag == qn("w:p") and not first.xpath("./w:pPr/w:sectPr"):
                paragraph = Paragraph(first, document._body)
            else:
                # An initial table has no body-level paragraph to host the pictures.
                element = OxmlElement("w:p")
                first.addprevious(element)
                paragraph = picture_paragraph(Paragraph(element, document._body))
            matrix = pdf_matrix(art_page, 216)
            for rect in regions:
                # Render the displayed placement, including soft masks, clipping,
                # rotation and reflection. The matrix and anchor use the same sheet.
                pix = display.get_pixmap(matrix=matrix, colorspace=pdf.csRGB, alpha=False, clip=rect)
                place_picture(paragraph, pix.tobytes("png"), rect)


def pdf_matrix(page, dpi):
    import pymupdf as pdf
    r = page.rect
    scale = min(dpi/72, (18_000_000/max(1., r.width*r.height))**.5, 9000/max(r.width, r.height))
    return pdf.Matrix(scale, scale)


def has_sideways_type(page):
    import pymupdf as pdf
    flags = pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES
    rotation = pdf.Matrix(page.rotation)
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            direction = pdf.Point(line["dir"]) * rotation
            if direction.x < .7 and any(span["text"].strip() for span in line["spans"]):
                return True
    return False


def append_text(document, entries):
    from docx.enum.section import WD_SECTION
    from docx.shared import Mm, Pt
    from docx.oxml.ns import qn
    section = document.add_section(WD_SECTION.NEW_PAGE)
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = Mm(21)
    section.top_margin = section.bottom_margin = Mm(20)
    for i, (number, text, scanned) in enumerate(entries):
        header = document.add_paragraph()
        header.paragraph_format.page_break_before = bool(i)
        label = "OCR 识别文字" if scanned else "可编辑原文"
        heading = header.add_run(f"第 {number} 页 · {label}")
        heading.bold = True
        heading.font.size = Pt(15)
        for line in text.splitlines() or ["未识别到可编辑文字。请核对前面的页面图像。"]:
            if line.strip():
                run = document.add_paragraph().add_run(line)
                run.font.name = "Calibri"
                run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")


def pdf_word(source, output, folder, mode):
    import pymupdf as pdf
    from docx import Document
    import logging
    logging.disable(logging.CRITICAL)
    docx = Document()
    text_entries = []
    with ExitStack() as resources, pdf.open(source) as doc:
        tessdata = None
        if doc.needs_pass:
            raise ExportError("PDF 有密码保护，请先解锁副本。")
        for i, page in enumerate(doc):
            write_status(folder, "progress.json", {"i": i, "n": len(doc), "msg": "正在转换 PDF 页面"})
            marks = page.get_bboxlog()
            native = any(mark[0] in {"fill-text", "stroke-text"} for mark in marks)
            # A photographed page with a native page number or scanner watermark
            # still needs OCR on its body. BBoxLog uses unrotated page coordinates.
            page_area = max(1., page.cropbox.get_area())
            has_scan = any(mark[0] == "fill-image" and pdf.Rect(mark[1]).get_area() > .58*page_area for mark in marks)
            text = page.get_text("text", sort=True).strip() if mode == EDITABLE else ""
            sparse_overlay = has_scan and len("".join(text.split())) < 70
            if mode == EDITABLE and native and not sparse_overlay:
                if has_sideways_type(page):
                    # pdf2docx can silently drop vertical or upside-down lines.
                    # Preserve their appearance and provide their existing text.
                    insert_facsimile(docx, page)
                    text_entries.append((i+1, text, False))
                else:
                    native_word_page(docx, doc, i)
            else:
                insert_facsimile(docx, page)
                if mode == EDITABLE and marks:
                    if not text or sparse_overlay:
                        write_status(folder, "progress.json", {"i": i, "n": len(doc), "msg": "正在本机识别扫描文字"})
                        dpi = max(1, int(72*pdf_matrix(page, 280).a))
                        if tessdata is None:
                            tessdata = resources.enter_context(ocr_tessdata())
                        tp = page.get_textpage_ocr(language="chi_sim+eng", dpi=dpi, full=True, tessdata=tessdata)
                        text = page.get_text("text", textpage=tp, sort=True).strip()
                    text_entries.append((i+1, text, True))
    if text_entries:
        append_text(docx, text_entries)
    docx.save(output)
    return sum(scanned for _, _, scanned in text_entries)


def worker(source, folder, mode):
    import logging
    logging.disable(logging.CRITICAL)
    try:
        source, folder = Path(source), Path(folder)
        if source.suffix.lower() in {".docx", ".doc"}:
            word_pdf(source, folder/"result.pdf", folder)
            import pymupdf as pdf
            with pdf.open(folder/"result.pdf") as doc:
                if not doc.page_count:
                    raise ExportError("转换所得 PDF 没有页面。")
            scans = 0
        else:
            scans = pdf_word(source, folder/"result.docx", folder, mode)
            from docx import Document
            Document(folder/"result.docx")
        write_status(folder, "done.json", {"ok": True, "scans": scans})
        return 0
    except Exception as exc:
        msg = describe_error(exc, "Word 排版" if source.suffix.lower() in {".doc", ".docx"} else "PDF 转 Word")
        write_status(folder, "done.json", {"ok": False, "message": msg})
        return 1


def stop_worker(proc, folder):
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    # COM servers may be launched by Windows outside the helper's process tree.
    office = read_status(folder, "office.json")
    if office:
        try:
            word = psutil.Process(office["pid"])
            if word.name().lower() == "winword.exe" and word.create_time() == office["born"]:
                children.append(word)
        except psutil.NoSuchProcess:
            pass
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    proc.kill()
    proc.wait()
    psutil.wait_procs(children, timeout=4)


def convert(source, destination, mode, expected, protected, check, progress):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source.suffix.lower() not in {".pdf", ".doc", ".docx"}:
        raise ExportError("请选择 PDF、DOC 或 DOCX 文件。")
    required = ".docx" if source.suffix.lower() == ".pdf" else ".pdf"
    if destination.suffix.lower() != required:
        raise ExportError("输出文件扩展名应为 "+required)
    guard([destination], [source, *protected])
    before = fingerprint(source)
    if not before:
        raise ExportError("找不到源文件。")
    check()
    with TemporaryDirectory(prefix=".lightscan-", dir=destination.parent) as temp, TemporaryDirectory(prefix="lsw-") as local:
        folder = Path(local)
        entry = [] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve().parents[1]/"main.py")]
        args = [sys.executable, *entry, "--conversion-worker", str(source), str(folder), mode]
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        last = None
        started = time.monotonic()
        try:
            while proc.poll() is None:
                check()
                state = read_status(folder, "progress.json")
                if state and state != last:
                    progress(state["i"], state["n"], state["msg"])
                    last = state
                if source.suffix.lower() != ".pdf" and time.monotonic()-started > 600:
                    raise ExportError("Word 排版超时。请检查源文件能否正常打开。")
                time.sleep(.12)
            check()
        finally:
            if proc.poll() is None:
                stop_worker(proc, folder)
        result = read_status(folder, "done.json")
        if proc.returncode or not result.get("ok"):
            raise ExportError(result.get("message", "文档转换进程未能完成。"))
        if fingerprint(source) != before:
            raise ExportError("转换期间源文件已变化，请重新转换。")
        guard([destination], [source, *protected])
        staging = Path(temp)
        staged = staging/("result"+required)
        shutil.copyfile(folder/staged.name, staged)
        commit([staged], [destination], {destination: expected}, staging)
        return destination, result.get("scans", 0)

