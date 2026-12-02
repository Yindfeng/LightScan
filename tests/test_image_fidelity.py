"""The preview and high-quality export must not add encoding artifacts to ink."""
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, JpegImagePlugin

from core.export import KINDS, raster_page
from core.jobs import Control, preview_job
from core.model import Geometry, Page, Settings
from core.sources import inspect


def ink_pattern():
    image = np.full((240, 320, 3), 245, np.uint8)
    image[30:205:7, 30:290] = (32, 32, 32)
    image[50:195, 70:260:9] = (185, 38, 55)
    image[80:190, 82:265:9] = (30, 65, 180)
    return image


class ImageFidelityTests(unittest.TestCase):
    def test_preview_and_full_detail_preserve_pixels_and_colored_strokes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pixels = ink_pattern()
            source = root / "原图.png"
            Image.fromarray(pixels).save(source, dpi=(300, 300))
            page = Page(inspect(source)[0], 0, rotation=3)
            geom = Geometry(None, 1., False, preserve_tones=True)
            with patch("core.jobs.analyze", side_effect=AssertionError("reuse geometry")):
                for full in (False, True):
                    preview = preview_job(page, root, Control(), geom, full)
                    with Image.open(preview.raw) as raw, Image.open(preview.result) as scan:
                        self.assertEqual(raw.format, "PNG")
                        self.assertEqual(scan.format, "PNG")
                        np.testing.assert_array_equal(np.asarray(raw), pixels)
                        np.testing.assert_array_equal(np.asarray(scan), np.rot90(pixels, 1))

    def test_high_quality_jpeg_keeps_color_at_one_pixel_stroke_edges(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pixels = ink_pattern()
            image = Image.fromarray(pixels)
            source = root / "source.png"
            image.save(source, dpi=(300, 300))
            page = Page(inspect(source)[0], 0, settings=Settings(paper="原始尺寸"))
            output = root / "scan.jpg"
            raster_page(image, page, output, KINDS[2], 300, 94)
            old = io.BytesIO()
            image.save(old, "JPEG", quality=94, subsampling=2)
            with Image.open(output) as result, Image.open(old) as reference:
                self.assertEqual(JpegImagePlugin.get_sampling(result), 0)
                new_error = np.abs(np.asarray(result).astype(float) - pixels).mean()
                old_error = np.abs(np.asarray(reference).astype(float) - pixels).mean()
                self.assertLess(new_error, old_error * .5)


if __name__ == "__main__":
    unittest.main()
