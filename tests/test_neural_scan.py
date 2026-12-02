from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from core.enhance import process, enhance, paper_fields
from core.export import export, destinations, KINDS
from core.jobs import Control, preview_job
from core.local_models import ModelUnavailable
from core.model import Geometry, Page, Settings
from core.restoration import apply_lighting, fit_paper_gain
from core.scanning import analyze
from core.sources import inspect, read_rgb


class NeuralScanTests(unittest.TestCase):
    def test_faint_strokes_crossing_hard_shadow_are_not_clipped(self):
        source = np.full((384, 288, 3), 230, np.uint8)
        source[:, 144:] = 130
        source[210, :144] = 200
        source[210, 144:] = 113
        ideal = np.full_like(source, 255)
        ideal[210] = 222
        gain = fit_paper_gain(source, ideal, paper_fields(source))
        self.assertIsNotNone(gain)
        corrected = apply_lighting(source, gain)
        result = enhance(corrected)
        self.assertLess(np.mean(result[210, :, 0] >= 250), .01)
        self.assertLess(result[210, 133, 0], 235)

    def test_model_cannot_replace_printed_detail_or_signature(self):
        # Deliberately make the model erase a signature and paint over a photo.
        # Only the exposed paper may determine the correction applied to them.
        source = np.full((384, 288, 3), 180, np.uint8)
        cv.line(source, (30, 250), (220, 265), (90, 30, 40), 1)
        source[65:145, 160:235] = (50, 70, 90)
        prediction = np.full_like(source, 225)
        prediction[65:145, 160:235] = 255
        fields = np.zeros((384, 288, 4), np.uint8)
        fields[:, :, 0] = 180
        fields[65:145, 160:235, 1] = 255
        gain = fit_paper_gain(source, prediction, fields)
        self.assertIsNotNone(gain)
        out = apply_lighting(source, gain)
        ink = np.all(source == (90, 30, 40), axis=2)
        self.assertLess(np.median(out[ink, 1]), 45)
        self.assertGreater(np.median(out[ink, 0] - out[ink, 1]), 60)
        self.assertLess(out[90, 190].max(), 125)
        self.assertGreater(out[30, 40].min(), 220)

    def test_high_resolution_export_reuses_preview_field(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = np.full((2400, 1800, 3), 208, np.uint8)
            # Thin colored marks cross both inference and output band boundaries.
            cv.line(raw, (140, 255), (1640, 1025), (130, 30, 40), 1)
            cv.putText(raw, "High resolution 0123456789", (120, 180), cv.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 2)
            source = root / "原图.png"
            Image.fromarray(raw).save(source, dpi=(300, 300))
            page = Page(inspect(source)[0], 0, settings=Settings(paper="原始尺寸", dpi=300))
            gain = np.ones((20, 15, 3), np.float32) * 1.08
            with patch("core.scanning.analyze_geometry", return_value=Geometry(None, 1, False)), \
                 patch("core.scanning.estimate_lighting", return_value=gain) as estimate:
                preview = preview_job(page, root, Control())
                self.assertEqual(estimate.call_count, 1)
                destination = root / "高清.png"
                outputs = destinations(destination, 1, KINDS[3])
                export([page], destination, KINDS[3], {path: None for path in outputs}, [source], {page.uid: preview.geom})
                self.assertEqual(estimate.call_count, 1)
            expected = process(read_rgb(page.source), page, preview.geom)
            with Image.open(outputs[0]) as result:
                self.assertEqual(result.size, (1800, 2400))
                np.testing.assert_array_equal(np.asarray(result), expected)
            with Image.open(preview.result) as result:
                self.assertLess(max(result.size), 2400)

    def test_unavailable_model_retains_geometry_and_requests_review(self):
        page = Page(None, 0)
        # A Source-like object is sufficient; input is never read in this test.
        from types import SimpleNamespace
        page = replace(page, source=SimpleNamespace(kind="image"))
        geom = Geometry(None, .9, False)
        rgb = np.full((300, 220, 3), 140, np.uint8)
        with patch("core.scanning.analyze_geometry", return_value=geom), \
             patch("core.scanning.estimate_lighting", side_effect=ModelUnavailable("restoration.onnx")):
            result = analyze(rgb, page)
        self.assertEqual(result.corners, geom.corners)
        self.assertIsNone(result.lighting)
        self.assertTrue(result.review)
        self.assertIn("基础增强", result.model_notice)


if __name__ == "__main__":
    unittest.main()
