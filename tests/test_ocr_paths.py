"""Windows OCR supports Unicode installations and TEMP without global changes."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont
import pymupdf as pdf

from core import conversion
from core.export import ExportError


class OcrPathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ocr-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.assets = self.root/"中文安装目录"/"assets"
        self.models = self.assets/"tessdata"
        self.models.mkdir(parents=True)
        for name in ("eng.traineddata", "chi_sim.traineddata"):
            (self.models/name).write_bytes(name.encode("ascii"))
        (self.models/"unrelated.txt").write_text("do not copy", encoding="utf8")
        self.unicode_temp = self.root/"中文临时目录"
        self.unicode_temp.mkdir()
        self.fallback = self.root/"system"/"Temp"
        self.fallback.mkdir(parents=True)

    @staticmethod
    def no_short_names(path):
        return str(path) if str(path).isascii() else None

    def fallback_environment(self, *, real_models=False):
        stack = ExitStack()
        if not real_models:
            stack.enter_context(patch.object(conversion, "ASSETS", self.assets))
        stack.enter_context(patch.object(conversion, "gettempdir", return_value=str(self.unicode_temp)))
        stack.enter_context(patch.object(conversion, "_ocr_ascii_path", side_effect=self.no_short_names))
        stack.enter_context(patch.dict(os.environ, {"SystemRoot": str(self.fallback.parent),
                                                   "WINDIR": str(self.fallback.parent),
                                                   "PROGRAMDATA": str(self.fallback.parent)}))
        return stack

    def test_unicode_install_and_temp_copy_only_models_and_cleanup(self):
        with self.fallback_environment():
            environment = dict(os.environ)
            with conversion.ocr_tessdata() as path:
                copied = Path(path)
                self.assertTrue(path.isascii())
                self.assertEqual(copied.parent, self.fallback)
                self.assertEqual({p.name for p in copied.iterdir()},
                                 {"eng.traineddata", "chi_sim.traineddata"})
                for name in ("eng.traineddata", "chi_sim.traineddata"):
                    self.assertEqual((copied/name).read_bytes(), (self.models/name).read_bytes())
                self.assertEqual(dict(os.environ), environment)
            self.assertFalse(copied.exists())
            self.assertEqual(dict(os.environ), environment)
        self.assertTrue((self.models/"unrelated.txt").exists())

    def test_temporary_models_are_removed_when_ocr_raises(self):
        with self.fallback_environment():
            with self.assertRaisesRegex(RuntimeError, "OCR failed"):
                with conversion.ocr_tessdata() as path:
                    copied = Path(path)
                    raise RuntimeError("OCR failed")
            self.assertFalse(copied.exists())
            self.assertEqual(list(self.fallback.iterdir()), [])

    def test_ascii_installation_does_not_copy_or_require_a_temp_folder(self):
        assets = self.root/"ascii-assets"
        model_dir = assets/"tessdata"
        model_dir.mkdir(parents=True)
        for name in ("eng.traineddata", "chi_sim.traineddata"):
            (model_dir/name).write_bytes(b"model")
        with patch.object(conversion, "ASSETS", assets), \
                patch.object(conversion, "TemporaryDirectory", side_effect=AssertionError("must not copy")):
            with conversion.ocr_tessdata() as path:
                self.assertEqual(Path(path), model_dir.resolve())
        self.assertTrue(model_dir.exists())

    def test_missing_models_and_unwritable_roots_have_actionable_errors(self):
        with self.fallback_environment(), \
                patch.object(conversion, "TemporaryDirectory", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(ExportError, "可写"):
                with conversion.ocr_tessdata():
                    self.fail("No usable directory")
        (self.models/"eng.traineddata").unlink()
        with patch.object(conversion, "ASSETS", self.assets):
            with self.assertRaisesRegex(ExportError, "模型不完整"):
                with conversion.ocr_tessdata():
                    self.fail("Missing language must not be silently ignored")

    def test_real_ocr_uses_fallback_with_unicode_temp_and_no_short_names(self):
        image = Image.new("RGB", (900, 400), "white")
        draw = ImageDraw.Draw(image)
        draw.text((45, 65), "Local OCR 2026", font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 55), fill="black")
        draw.text((45, 170), "材料登记表", font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 55), fill="black")
        import io
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        with self.fallback_environment(real_models=True), pdf.open() as doc:
            page = doc.new_page(width=450, height=200)
            page.insert_image(page.rect, stream=stream.getvalue())
            with conversion.ocr_tessdata() as path:
                copied = Path(path)
                self.assertEqual(copied.parent, self.fallback)
                textpage = page.get_textpage_ocr(language="chi_sim+eng", dpi=144, full=True, tessdata=path)
                text = page.get_text(textpage=textpage)
                self.assertIn("Local OCR 2026", text)
                self.assertIn("登记表", text.replace(" ", ""))
            self.assertFalse(copied.exists())


if __name__ == "__main__":
    unittest.main()
