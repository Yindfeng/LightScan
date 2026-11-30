import unittest

import cv2 as cv
import numpy as np

from core.geometry import _remove_tabletop, frame_filling_paper


def clipped_sheet():
    h, w = 760, 530
    y, x = np.mgrid[:h, :w]
    left = 6+17*(y/h)**1.7
    bottom = h-4-21*np.exp(-((x/w-.50)/.20)**2)
    paper = (x >= left) & (y < bottom)
    gray = np.uint8(np.where(paper, 166+53*x/w, 11))
    return cv.cvtColor(gray, cv.COLOR_GRAY2RGB), paper


class ClippedCurvedSheetTests(unittest.TestCase):
    def test_two_edges_outside_frame_and_a_concave_edge(self):
        rgb, paper = clipped_sheet()
        g = frame_filling_paper(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))
        self.assertIsNotNone(g)
        self.assertFalse(g.review)
        self.assertEqual(g.corners[1], (1., 0.))
        out = _remove_tabletop(rgb, rgb, g.outline)
        # Check the inward bow specifically. A convex hull would leave a strip of desk there.
        self.assertTrue(np.all(out[-15:, 245:285] == 255))
        self.assertLess(np.mean(np.min(out[~paper], axis=1) < 70), .001)
        interior = cv.erode(paper.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        np.testing.assert_array_equal(out[interior], rgb[interior])

    def test_color_and_black_ink_touching_clipped_and_measured_sides(self):
        rgb, paper = clipped_sheet()
        h, w = paper.shape
        cv.line(rgb, (w-56, 305), (w-1, 305), (17, 20, 20), 5)
        cv.line(rgb, (156, 29), (160, 0), (182, 25, 46), 5)
        # A blue flourish ends at the measured (curved) bottom of the sheet.
        cv.line(rgb, (251, h-57), (265, h-18), (15, 26, 124), 4)
        rgb[~paper] = 11
        g = frame_filling_paper(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))
        self.assertIsNotNone(g)
        out = _remove_tabletop(rgb, rgb, g.outline)
        np.testing.assert_array_equal(out[299:311, w-62:], rgb[299:311, w-62:])
        np.testing.assert_array_equal(out[:32, 145:170], rgb[:32, 145:170])
        blue = np.all(rgb == [15, 26, 124], axis=2)
        self.assertGreater(np.all(out[blue] == rgb[blue], axis=1).mean(), .97)

    def test_dark_internal_border_and_one_visible_side_are_insufficient(self):
        for n_sides in (1, 2):
            gray = np.full((710, 520), 202, np.uint8)
            gray[:, :22] = 12
            if n_sides == 2:
                gray[-16:, :] = 12
            cv.rectangle(gray, (50, 80), (470, 640), 20, 3)
            with self.subTest(n_sides=n_sides):
                self.assertIsNone(frame_filling_paper(gray))
