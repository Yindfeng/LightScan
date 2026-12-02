"""Preserve real margin marks when a rejected surface leaves a bad silhouette."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from core.geometry import analyze, crop_cuts_ink, _retain_safe_plane
from core.local_models import ModelUnavailable
from core.model import Geometry


class OutlineFallbackTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((720, 560, 3), 175, np.uint8)
        cv.putText(self.image, 'MARGIN NOTE', (30, 65), cv.FONT_HERSHEY_SIMPLEX,
                   .8, (35, 35, 35), 2, cv.LINE_AA)
        for y in (220, 300, 380, 460):
            cv.putText(self.image, 'Printed text 123', (90, y), cv.FONT_HERSHEY_SIMPLEX,
                       .8, (35, 35, 35), 2, cv.LINE_AA)
        self.quad = ((.015, .015), (.985, .015), (.985, .985), (.015, .985))
        self.mask = ((.02, .16), (.98, .16), (.98, .98), (.02, .98))
        self.geometry = Geometry(self.quad, .82, False, angle=1.4, outline=self.mask)
        self.page = SimpleNamespace(corners=None, native=False, source=SimpleNamespace(kind='image'))

    def test_safe_quad_survives_without_mask_that_excludes_margin_note(self):
        self.assertTrue(crop_cuts_ink(self.image, self.geometry))
        self.assertFalse(crop_cuts_ink(self.image, replace(self.geometry, outline=None)))
        with patch('core.geometry.clean_page', return_value=False), \
                patch('core.geometry._analyze', return_value=self.geometry) as locate:
            output = analyze(self.image, self.page)
        locate.assert_called_once()
        self.assertEqual(output, replace(self.geometry, outline=None))

    def test_quad_that_also_excludes_note_still_falls_back_to_full_frame(self):
        unsafe = replace(self.geometry, corners=self.mask)
        self.assertTrue(crop_cuts_ink(self.image, replace(unsafe, outline=None)))
        with patch('core.geometry.clean_page', return_value=False), \
                patch('core.geometry._analyze', return_value=unsafe) as locate:
            output = analyze(self.image, self.page)
        self.assertEqual(locate.call_count, 2)
        self.assertIsNone(output.corners)
        self.assertTrue(output.review)

    def test_surface_and_table_mapping_are_not_detached_from_their_outline(self):
        for extra in ({'surface': np.zeros((5, 5, 2), np.float32)},
                      {'grid': self.quad}, {'mesh': object()}):
            geometry = replace(self.geometry, **extra)
            self.assertIs(_retain_safe_plane(self.image, geometry), geometry)

    def test_fallback_keeps_model_notice_and_manual_crop_remains_explicit(self):
        with patch('core.geometry.clean_page', return_value=False), \
                patch('core.geometry._analyze', side_effect=[ModelUnavailable('test'), self.geometry]):
            output = analyze(self.image, self.page)
        self.assertEqual(output.corners, self.quad)
        self.assertIsNone(output.outline)
        self.assertTrue(output.review)
        self.assertIn('test', output.model_notice)
        manual = SimpleNamespace(corners=self.quad, native=False, source=self.page.source)
        with patch('core.geometry._analyze', return_value=self.geometry):
            self.assertIs(analyze(self.image, manual), self.geometry)


if __name__ == '__main__':
    unittest.main()
