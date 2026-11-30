import io
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pymupdf as pdf
from docx import Document
from docx.oxml.ns import qn
from PIL import Image, ImageDraw

from core.conversion import EDITABLE, FACSIMILE, pdf_word


def corner_picture():
    image = Image.new("RGBA", (120, 84), (210, 210, 210, 190))
    draw = ImageDraw.Draw(image)
    for x, y, color in [(0, 0, "red"), (96, 0, "green"), (0, 60, "blue"), (96, 60, "orange")]:
        draw.rectangle((x, y, x + 23, y + 23), fill=color)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def picture_anchors(document):
    """Read the actual embedded pixels, the relative reference, and the Word extents."""
    placements = []
    for anchor in document._element.body.xpath(".//wp:anchor"):
        offsets = []
        for axis in ("H", "V"):
            pos = anchor.find(qn(f"wp:position{axis}"))
            assert pos.get("relativeFrom") == "page"
            offsets.append(int(pos.find(qn("wp:posOffset")).text) / 12700)
        extent = anchor.find(qn("wp:extent"))
        w, h = (int(extent.get(axis)) / 12700 for axis in ("cx", "cy"))
        x, y = offsets
        rid = anchor.xpath(".//a:blip")[0].get(qn("r:embed"))
        with Image.open(io.BytesIO(document.part.related_parts[rid].blob)) as bitmap:
            placements.append((pdf.Rect(x, y, x + w, y + h), bitmap.convert("RGB")))
        assert not anchor.xpath(".//a:srcRect")
    return placements


class WordPictureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_rotated_crop_repeated_soft_masked_photos_remain_whole_with_editable_text(self):
        for rotation in (0, 90, 180, 270):
            with self.subTest(rotation=rotation), pdf.open() as source:
                page = source.new_page(width=690, height=740)
                crop = pdf.Rect(110, 120, 610, 680)
                # One placement straddles the crop edge. Both share one image xref.
                r1, r2 = pdf.Rect(105, 218, 345, 386), pdf.Rect(437, 492, 605, 660)
                page.draw_rect(r1, color=None, fill=(.1, .55, .7))
                page.draw_rect(r2, color=None, fill=(.65, .13, .7))
                xref = page.insert_image(r1, stream=corner_picture())
                page.insert_image(r2, xref=xref, rotate=90)
                page.insert_text((275, 432), "Editable caption", fontsize=10, rotate=rotation)
                page.set_cropbox(crop)
                page.set_rotation(rotation)
                src = self.folder / "native.pdf"
                out = self.folder / "native.docx"
                source.save(src)
                self.assertEqual(pdf_word(src, out, self.folder, EDITABLE), 0)
                doc = Document(out)
                self.assertEqual(len(doc.sections), 1)
                self.assertAlmostEqual(doc.sections[0].page_width.pt, page.rect.width, delta=.05)
                self.assertAlmostEqual(doc.sections[0].page_height.pt, page.rect.height, delta=.05)
                self.assertIn("Editable caption", "".join(t.text for t in doc._element.body.xpath(".//w:t")))
                placements = picture_anchors(doc)
                self.assertEqual(len(placements), 2)
                expected = [(pdf.Rect(i["bbox"]) * page.rotation_matrix) & page.rect
                            for i in page.get_image_info()]
                display = page.get_displaylist()
                for rect, picture in placements:
                    closest = min(expected, key=lambda r: sum(abs(i-j) for i, j in zip(r, rect)))
                    self.assertLess(max(abs(a-b) for a, b in zip(closest, rect)), .02)
                    pix = display.get_pixmap(matrix=pdf.Matrix(3, 3), clip=closest, alpha=False)
                    reference = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    actual = picture.resize(reference.size)
                    # Sample the corners, edges, and translucent center over the PDF background.
                    for x in (.025, .5, .975):
                        for y in (.025, .5, .975):
                            xy = (int(x * actual.width), int(y * actual.height))
                            err = np.subtract(actual.getpixel(xy), reference.getpixel(xy), dtype=int)
                            self.assertLessEqual(max(abs(err)), 5)

    def test_oversize_scan_and_facsimile_fit_word_without_losing_page_edges(self):
        src = self.folder / "wide.pdf"
        with pdf.open() as source:
            for width, height in [(2000, 1400), (360, 600)]:
                page = source.new_page(width=width, height=height)
                page.insert_image(page.rect, stream=corner_picture(), keep_proportion=False)
                # Existing invisible OCR makes this a searchable scan.
                page.insert_text((20, 40), "Searchable scan layer " * 5, fontsize=5, render_mode=3)
            source.save(src)
            for mode, count in ((FACSIMILE, 0), (EDITABLE, 2)):
                with self.subTest(mode=mode):
                    out = self.folder / "out.docx"
                    self.assertEqual(pdf_word(src, out, self.folder, mode), count)
                    doc = Document(out)
                    pictures = picture_anchors(doc)
                    self.assertEqual(len(pictures), 2)
                    self.assertEqual(len(doc.sections), 2 + bool(count))
                    for page, (rect, image), section in zip(source, pictures, doc.sections):
                        self.assertLessEqual(max(section.page_width.pt, section.page_height.pt), 1584)
                        if max(page.rect.width, page.rect.height) > 1584:
                            self.assertAlmostEqual(max(rect.width, rect.height), 297*72/25.4, delta=.05)
                        self.assertAlmostEqual(rect.width, section.page_width.pt, delta=.05)
                        self.assertAlmostEqual(rect.height, section.page_height.pt, delta=.05)
                        self.assertAlmostEqual(rect.width/rect.height, page.rect.width/page.rect.height, places=3)
                        self.assertEqual(rect.top_left, pdf.Point(0, 0))
                        for x, y, color in [(.02, .02, "red"), (.98, .02, "green"),
                                            (.02, .98, "blue"), (.98, .98, "orange")]:
                            xy = (int(x * image.width), int(y * image.height))
                            expected = Image.new("RGB", (1, 1), color).getpixel((0, 0))
                            self.assertLess(max(abs(a-b) for a, b in zip(image.getpixel(xy), expected)), 8)

    def test_plain_jpeg_is_embedded_verbatim_but_pdf_clip_is_honored(self):
        original = io.BytesIO()
        with Image.open(io.BytesIO(corner_picture())) as image:
            image.convert("RGB").save(original, format="JPEG", quality=94)
        data = original.getvalue()
        src, out = self.folder / "jpeg.pdf", self.folder / "jpeg.docx"
        with pdf.open() as source:
            for clip in (False, True):
                page = source.new_page(width=1900, height=2300)
                xref = page.insert_image(page.rect, stream=data, keep_proportion=False)
                source.xref_set_key(xref, "ColorSpace", "/DeviceRGB")
                if clip:
                    stream = page.get_contents()[0]
                    source.update_stream(stream, b"q 950 0 950 2300 re W n\n" + page.read_contents() + b"\nQ")
            source.save(src)
        pdf_word(src, out, self.folder, FACSIMILE)
        doc = Document(out)
        with ZipFile(out) as archive:
            pictures = [archive.read(path) for path in archive.namelist() if path.startswith("word/media/")]
        self.assertEqual(pictures.count(data), 1)
        self.assertEqual(len(pictures), 2)
        plain, clipped = picture_anchors(doc)
        self.assertGreater(plain[1].getpixel((3, 3))[0] - plain[1].getpixel((3, 3))[1], 80)
        self.assertEqual(clipped[1].getpixel((3, 3)), (255, 255, 255))

    def test_sideways_native_text_is_preserved_without_ocr(self):
        src, out = self.folder / "lateral.pdf", self.folder / "lateral.docx"
        with pdf.open() as source:
            page = source.new_page()
            page.insert_text((74, 88), "Original rotated caption")
            page.insert_image(pdf.Rect(40, 185, 300, 355), stream=corner_picture())
            page.set_rotation(90)
            source.save(src)
        self.assertEqual(pdf_word(src, out, self.folder, EDITABLE), 0)
        doc = Document(out)
        self.assertEqual(len(doc.sections), 2)
        self.assertEqual(len(picture_anchors(doc)), 1)
        content = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Original rotated caption", content)
        self.assertIn("可编辑原文", content)
        self.assertNotIn("OCR", content)


if __name__ == "__main__":
    unittest.main()
