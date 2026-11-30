from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pymupdf as pdf

from core.errors import describe_error
from core.export import export, KINDS, ExportError
from core.jobs import Control, import_job, preview_job
from core.model import Page
from core.sources import inspect, verify, InputError


class OtherComputerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.cache = self.dir / "session"
        self.cache.mkdir()

    def test_missing_models_still_export_processed_photo_and_scanned_pdf(self):
        data = np.full((440, 320, 3), 172, np.uint8)
        data[40:400:26, 25:295] = 31
        photo = self.dir / "普通照片.jpg"
        Image.fromarray(data).save(photo)
        scan = self.dir / "扫描页.pdf"
        with pdf.open() as doc:
            page = doc.new_page(width=160, height=220)
            page.insert_image(page.rect, filename=str(photo))
            doc.save(scan)
        pages = [Page(inspect(f)[0], i) for i, f in enumerate((photo, scan))]
        with patch("core.local_models._session", side_effect=ImportError("missing DLL")), \
             patch("core.geometry._net", None), \
             patch("core.geometry.cv.dnn.readNetFromONNX", side_effect=OSError(2, "absent")):
            geometries = {}
            for p in pages:
                preview = preview_job(p, self.cache, Control())
                self.assertTrue(preview.geom.model_notice)
                with Image.open(preview.result) as image:
                    self.assertGreater(np.median(image), 235)
                geometries[p.uid] = preview.geom
            out = self.dir / "输出.pdf"
            export(pages, out, KINDS[0], {out: None}, [photo, scan], geometries)
        with pdf.open(out) as doc:
            self.assertEqual(len(doc), 2)
            self.assertTrue(all(page.get_images() for page in doc))

    def test_folder_import_includes_word_and_checks_original_on_export(self):
        word = self.dir / "会议.docx"
        word.write_bytes(b"mocked rendering input")
        picture = self.dir / "照片.png"
        Image.new("RGB", (48, 60), "white").save(picture)
        def render(source, dest, *args):
            with pdf.open() as doc:
                doc.new_page().insert_text((40, 50), "Vector text")
                doc.save(dest)
        with patch("core.jobs.convert", side_effect=render):
            sources, issues, inputs = import_job([self.dir], Control(), self.cache)
        self.assertFalse(issues)
        self.assertEqual({s.name for s in sources}, {word.name, picture.name})
        self.assertIn(word.resolve(), inputs)
        made = next(s for s in sources if s.original)
        self.assertEqual(made.kind, "native")
        word.write_bytes(b"changed external file")
        with self.assertRaises(InputError):
            verify(made)

    def test_missing_office_does_not_block_valid_sibling_images(self):
        word = self.dir / "旧文档.doc"
        word.touch()
        pic = self.dir / "照片.jpg"
        Image.new("RGB", (40, 40), "white").save(pic)
        with patch("core.jobs.convert", side_effect=ExportError("需要本机 Word 或 LibreOffice")):
            sources, issues, _ = import_job([word, pic], Control(), self.cache)
        self.assertEqual([s.name for s in sources], [pic.name])
        self.assertIn("LibreOffice", issues[0])
        self.assertFalse(list(self.cache.iterdir()))

    def test_file_access_error_is_distinct_from_format_error(self):
        msg = describe_error(PermissionError(13, "denied"), "导出")
        self.assertIn("权限", msg)
        self.assertIn("导出", msg)
        self.assertNotIn("损坏", msg)
