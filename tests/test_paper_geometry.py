import unittest

import cv2 as cv
import numpy as np

from core.surface import _boundary, rectify
from core.visible_edges import visible_edges


class PaperGeometryTests(unittest.TestCase):
    def test_dense_identity_preserves_pixels_and_edges_across_processing_bands(self):
        image = np.random.default_rng(32).integers(0, 256, (410, 280, 3), dtype=np.uint8)
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 45))
        grid = np.float32(np.stack([u, v], axis=-1))
        np.testing.assert_array_equal(rectify(image, grid), image)

    def test_single_printed_rule_is_not_a_paper_edge(self):
        strip = np.full((400, 300, 3), 225, dtype=np.uint8)
        strip[:, 53:55] = 20
        along = np.linspace(.1, .9, 45)
        _, confirmed = _boundary(strip, along, np.full_like(along, .18), 1)
        self.assertFalse(confirmed)

    def test_extrapolates_a_physical_corner_outside_the_camera_frame(self):
        image = np.full((550, 430, 3), (56, 67, 85), dtype=np.uint8)
        corners = np.float32([[56, 85], [335, -23], [398, 460], [117, 527]])
        cv.fillConvexPoly(image, corners.astype(int), (231, 228, 217), cv.LINE_AA)
        for y in range(150, 420, 30):
            cv.putText(image, "Meeting notes", (115, y), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (40, 40, 40), 1, cv.LINE_AA)
        result = visible_edges(image)
        self.assertIsNotNone(result)
        detected = np.float32(result[0]) * [429, 549]
        self.assertLess(np.max(np.linalg.norm(detected - corners, axis=1)), 5)
