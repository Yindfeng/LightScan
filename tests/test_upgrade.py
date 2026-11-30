import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
import pymupdf as pdf
from docx import Document
from PIL import Image, ImageDraw, ImageFont

from core.conversion import EDITABLE, FACSIMILE, pdf_word, word_pdf
from core.export import ExportError
from core.geometry import skew


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_text_skew_without_paper_edges(self):
        im = Image.new("RGB", (850, 1120), "white")
        draw = ImageDraw.Draw(im)
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
        for y in range(100, 930, 75):
            draw.text((65, y), "学校教学材料收集登记表 2026", font=font, fill="#303030")
        for angle in (-9., 0., 11.):
            test = im.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white")
            self.assertAlmostEqual(skew(np.asarray(test)), -angle, delta=.65)

    def test_scanned_pdf_with_native_footer_gets_editable_ocr(self):
        picture = Image.new("RGB", (900, 1250), "white")
        draw = ImageDraw.Draw(picture)
        draw.text((60, 150), "材料核对登记表", fill="black", font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 55))
        draw.text((60, 300), "Office review 2026", fill="black", font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 48))
        pic = self.dir/"scan.png"
        picture.save(pic)
        origin = self.dir/"mixed.pdf"
        with pdf.open() as source:
            p = source.new_page()
            p.insert_text((70, 120), "Editable native letter")
            p = source.new_page(width=450, height=625)
            p.insert_image(p.rect, filename=str(pic))
            p.insert_text((70, 610), "Scanned copy")
            source.save(origin)
        dest = self.dir/"edit.docx"
        self.assertEqual(pdf_word(origin, dest, self.dir, EDITABLE), 1)
        doc = Document(dest)
        text = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Editable native letter", text)
        self.assertIn("Office review 2026", text)
        self.assertIn("登记表", text.replace(" ", ""))
        dst = self.dir/"appearance.docx"
        self.assertEqual(pdf_word(origin, dst, self.dir, FACSIMILE), 0)
        with ZipFile(dst) as z:
            self.assertEqual(z.read("word/document.xml").count(b"<wp:anchor "), 2)

    def test_external_template_is_not_fetched(self):
        source = self.dir/"linked.docx"
        with ZipFile(source, "w", ZIP_DEFLATED) as z:
            z.writestr("word/_rels/settings.xml.rels", '<Relationships><Relationship TargetMode="External" '
                       'Type="attachedTemplate" Target="https://example.invalid/style.dotx"/></Relationships>')
        with self.assertRaisesRegex(ExportError, "外部"):
            word_pdf(source, self.dir/"out.pdf", self.dir)
        self.assertFalse((self.dir/"out.pdf").exists())

