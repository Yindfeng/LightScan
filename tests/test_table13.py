import unittest

import cv2 as cv
import numpy as np

from core.table_geometry import flatten_table, measure_table


class CurvedTableTests(unittest.TestCase):
    def setUp(self):
        self.paper = np.full((920, 710, 3), 224, np.uint8)
        for y in (140, 240, 380, 520, 665, 800):
            cv.line(self.paper, (75, y), (625, y), (45, 45, 45), 1, cv.LINE_AA)
        for x in (75, 235, 417, 625):
            cv.line(self.paper, (x, 140), (x, 800), (45, 45, 45), 1, cv.LINE_AA)
        cv.circle(self.paper, (335, 605), 32, (201, 43, 53), 4, cv.LINE_AA)
        for x, y in ((0, 0), (709, 0), (0, 919), (709, 919)):
            cv.circle(self.paper, (x, y), 8, (30, 80, 152), -1)
        yy, xx = np.indices(self.paper.shape[:2], dtype=np.float32)
        dx = 3.8 * np.sin(2*np.pi*yy/919) * np.sin(np.pi*xx/709)
        dy = 5.2 * np.sin(2*np.pi*xx/709) * np.sin(np.pi*yy/919)
        self.bent = cv.remap(self.paper, xx+dx, yy+dy, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)

    @staticmethod
    def row_spread(image, y):
        # Trace the measured dark centre away from crossings, independently of the mesh estimator.
        xs = [x for x in range(96, 613, 4) if min(abs(x-235), abs(x-417)) > 12]
        values = image[y-10:y+11, xs, 1].astype(float)
        weights = np.maximum(190-values, 0)
        centres = np.sum(np.arange(21)[:, None]*weights, axis=0)/weights.sum(axis=0)
        low, high = np.percentile(centres, [5, 95])
        return high-low

    def test_warped_rules_are_straightened_with_whole_page_and_seal_intact(self):
        mesh = measure_table(self.bent)
        self.assertIsNotNone(mesh)
        fixed = flatten_table(self.bent, mesh)
        self.assertEqual(fixed.shape, self.bent.shape)
        for y in (240, 380, 520, 665):
            self.assertGreater(self.row_spread(self.bent, y), 5)
            self.assertLess(self.row_spread(fixed, y), 1)
        for y in (0, -1):
            for x in (0, -1):
                np.testing.assert_array_equal(fixed[y, x], self.bent[y, x])
        red = (fixed[:, :, 0] > 150) & (fixed[:, :, 1] < 100)
        ys, xs = np.where(red)
        self.assertLess(abs(np.ptp(xs)/np.ptp(ys)-1), .04)
        self.assertGreater(red.sum(), 750)

    def test_straight_grid_and_isolated_rules_do_not_warp_the_page(self):
        self.assertIsNone(measure_table(self.paper))
        lines = np.full_like(self.paper, 225)
        for y in (140, 240, 380, 520, 665, 800):
            cv.line(lines, (75, y), (625, y+13), (45, 45, 45), 2)
        self.assertIsNone(measure_table(lines))
        self.assertIs(flatten_table(lines, None), lines)

