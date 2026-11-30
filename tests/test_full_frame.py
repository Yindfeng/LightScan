import unittest

import cv2 as cv
import numpy as np

from core.geometry import frame_filling_paper, straighten, table_frame, warp


class NearFramePaper(unittest.TestCase):
    def test_three_edges_and_clipped_fourth_keep_bottom_ink(self):
        rgb = np.full((820, 600, 3), 9, np.uint8)
        sheet = np.array([(4, 23), (589, 8), (566, 864), (31, 858)])
        cv.fillConvexPoly(rgb, sheet, (189, 189, 189))
        cv.line(rgb, (115, 819), (480, 819), (205, 26, 46), 5)
        geometry = frame_filling_paper(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))
        self.assertIsNotNone(geometry)
        self.assertFalse(geometry.review)
        self.assertEqual([p[1] for p in geometry.corners[2:]], [1., 1.])
        result = straighten(rgb, geometry, 0)
        self.assertLess(np.mean(result[:, :3, 0] < 65), .005)
        red = (result[:, :, 0] > 135) & (result[:, :, 1] < 100)
        self.assertGreater(red[-10:].sum(), 780)

    def test_internal_table_does_not_become_the_boundary_of_a_page(self):
        image = np.full((800, 600), 218, np.uint8)
        cv.rectangle(image, (44, 84), (552, 710), 29, 5)
        self.assertIsNone(frame_filling_paper(image))
        image[:24] = 14
        image[:, :10] = 14
        self.assertIsNone(frame_filling_paper(image))

    def test_only_multiple_cells_support_geometric_table_refinement(self):
        rgb = np.full((640, 820, 3), 213, np.uint8)
        corners = np.float32([(120, 100), (716, 112), (730, 513), (107, 496)])
        cv.polylines(rgb, [corners.astype(int)], True, (30, 30, 30), 2)
        self.assertIsNone(table_frame(rgb))
        for frac in (.25, .5, .75):
            left, right = np.rint(corners[[0, 1]]*(1-frac)+corners[[3, 2]]*frac).astype(int)
            cv.line(rgb, left, right, (30, 30, 30), 2)
        grid = table_frame(rgb)
        self.assertIsNotNone(grid)
        unit = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
        aligned = warp(rgb, unit, grid)
        ink = np.uint8(aligned[:, :, 0] < 140)
        outline = max(cv.findContours(ink, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
        x, y, w, h = cv.boundingRect(outline)
        self.assertGreater(cv.contourArea(outline)/((w-1)*(h-1)), .988)
        self.assertGreater(x, 50)
        self.assertGreater(y, 60)


if __name__ == '__main__':
    unittest.main()
