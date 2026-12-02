"""Keep synthetic white padding out of neural scan illumination estimates."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from core.enhance import enhance, process
from core.geometry import small, straighten
from core.model import Geometry
from core.restoration import apply_lighting
from core.scanning import analyze


def curved_sheet():
    h, w = 640, 520
    source = np.full((h, w, 3), 50, np.uint8)
    rows = np.arange(35, 606)
    left = 35 + 45 * np.sin(np.pi * (rows - 35) / 570)
    polygon = np.concatenate((np.column_stack((left, rows)), [[480, 605], [480, 35]])).astype(np.int32)
    cv.fillPoly(source, [polygon], (180, 180, 180))
    outline = tuple(map(tuple, polygon / np.array([w - 1, h - 1])))
    return source, outline, rows[60:-60], left[60:-60]


class NeuralOutlineTests(unittest.TestCase):
    def test_neutral_field_does_not_add_gray_halo_at_curved_paper_edge(self):
        source, outline, rows, left = curved_sheet()
        page = SimpleNamespace(native=False, rotation=0)
        base = Geometry(None, 1., False, outline=outline)
        neural = replace(base, lighting=np.ones((20, 16, 3), np.float32))
        for scale in (1, 3):
            with self.subTest(scale=scale):
                image = cv.resize(source, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
                baseline = process(image, page, base)
                result = process(image, page, neural)
                # A formerly gray border appeared even with a no-op light field:
                # the median two pixels inside the paper dropped from 255 to 221.
                y = rows * scale
                x = ((left + 2) * scale).astype(int)
                self.assertGreater(np.percentile(baseline[y, x], 5), 250)
                self.assertGreater(np.percentile(result[y, x], 5), 250)

    def test_paper_mask_follows_perspective_orientation_and_deskew_padding(self):
        source, outline, _, _ = curved_sheet()
        page = SimpleNamespace(native=False, rotation=0)
        corners = ((.02, .02), (.98, .03), (.97, .97), (.03, .98))
        for turns in (0, 1):
            with self.subTest(turns=turns):
                geom = Geometry(corners, 1., False, outline=outline, turns=turns,
                                angle=2.3, lighting=np.ones((20, 16, 3), np.float32))
                result = process(source, page, geom)
                # The source contains no ink. Perspective/rotation padding must
                # not create an apparent dark border on its otherwise blank page.
                self.assertLess(np.mean(result[:, :, 0] < 245), .003)
                self.assertGreater(np.percentile(result[:, :, 0], 1), 250)

    def test_outline_light_field_stays_in_source_coordinates_through_export(self):
        source, outline, _, _ = curved_sheet()
        # Uneven illumination and a faint mark near a curved paper edge expose
        # swapped axes or a gain field accidentally fitted after the rotation.
        source = np.uint8(source.astype(float) * np.linspace(.72, 1., source.shape[1])[None, :, None])
        cv.line(source, (93, 90), (120, 530), (65, 80, 105), 2)
        page = SimpleNamespace(native=False, rotation=0)
        base = Geometry(((.02, .02), (.98, .03), (.97, .97), (.03, .98)),
                        1., False, outline=outline, turns=1, angle=2.3)
        gain = np.broadcast_to(np.linspace(1.45, 1.05, 16)[None, :, None], (20, 16, 3)).astype(np.float32).copy()
        preview = small(source, 420)
        with patch('core.scanning.analyze_geometry', return_value=base), \
             patch('core.scanning.estimate_lighting', return_value=gain) as estimate:
            geometry = analyze(preview, page)
        measured, mask = estimate.call_args.args
        np.testing.assert_array_equal(measured, preview)
        self.assertEqual(mask.shape, preview.shape[:2])
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[mask.shape[0]//2, mask.shape[1]//2])
        for scale in (1, 3):
            image = cv.resize(source, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
            expected = straighten(enhance(apply_lighting(image, gain), outline), base, 0, edge_source=image)
            with patch('core.restoration.infer', side_effect=AssertionError('reuse preview gain')):
                result = process(image, page, geometry)
            np.testing.assert_array_equal(result, expected)

    def test_page_without_outline_measures_the_aligned_scan(self):
        source, _, _, _ = curved_sheet()
        page = SimpleNamespace(native=False, rotation=0)
        base = Geometry(None, 1., False, turns=1)
        with patch('core.scanning.analyze_geometry', return_value=base), \
             patch('core.scanning.estimate_lighting', return_value=None) as estimate:
            analyze(source, page)
        np.testing.assert_array_equal(estimate.call_args.args[0], np.rot90(source, 1))


if __name__ == "__main__":
    unittest.main()
