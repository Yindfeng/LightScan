"""Preserve coherent pale dyes and printed panels without retaining paper tint."""
import unittest

import cv2 as cv
import numpy as np

from core.enhance import enhance


class FaintColorTests(unittest.TestCase):
    def test_pale_orange_and_blue_stroke_centers_retain_color(self):
        for ink, high, low, minimum in (((202, 183, 173), 0, 2, 35),
                                        ((196, 183, 177), 0, 2, 10),
                                        ((170, 189, 200), 2, 0, 35)):
            with self.subTest(ink=ink):
                source = np.full((280, 440, 3), 225, np.uint8)
                cv.putText(source, '0.3 mm', (35, 105), cv.FONT_HERSHEY_SIMPLEX,
                           1.5, ink, 3, cv.LINE_AA)
                mask = np.all(source == ink, axis=2)
                result = enhance(source)
                center = np.median(result[mask], axis=0)
                self.assertGreater(center[high]-center[low], minimum)
                self.assertLess(center[low], 230)
                self.assertGreater(np.percentile(result[180:230], 1), 248)

    def test_broken_page_edge_does_not_turn_printed_header_into_white_balance(self):
        # A blue printed header meets a slightly clipped/wavy camera edge.
        # Its visible color boundary has a short break, as on a photographed
        # book header. The page beneath it is neutral and must still whiten.
        for gap in (6, 12):
            with self.subTest(edge_gap=gap):
                source = np.full((720, 520, 3), 225, np.uint8)
                source[:8] = (90, 65, 45)
                source[:, :6] = (90, 65, 45)
                source[8:88, 6:476] = (145, 175, 204)
                source[34:34+gap, :6] = (145, 175, 204)
                cv.putText(source, 'Section 2', (170, 73), cv.FONT_HERSHEY_SIMPLEX,
                           .6, (45, 45, 45), 1, cv.LINE_AA)
                result = enhance(source)
                panel = np.median(result[25:55, 40:430], axis=(0, 1))
                self.assertGreater(panel[2]-panel[0], 45)
                self.assertGreater(panel[2]-panel[1], 15)
                self.assertLess(panel.max(), 250)
                self.assertGreater(np.percentile(result[140:300, 40:470], 1), 248)

    def test_neutral_pencil_and_small_random_chroma_are_not_colored(self):
        rng = np.random.default_rng(32)
        source = np.uint8(225+rng.integers(-2, 3, (320, 420, 3)))
        source[140:143, 40:380] = 204
        result = enhance(source)
        self.assertLess(np.median(result[140:143, 60:360]), 235)
        self.assertLess(np.percentile(np.ptp(result[140:143, 60:360], axis=2), 99), 3)
        self.assertGreater(np.percentile(result[190:290, 40:380], 1), 248)


if __name__ == '__main__':
    unittest.main()
