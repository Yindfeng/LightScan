"""Independent original synthetic regression tests from the sampler audit."""
from unittest import TestCase, main, mock
import cv2 as cv
import numpy as np
from core import geometry
from core.model import Geometry


class BoundedSamplingTests(TestCase):
    @staticmethod
    def crop():
        return Geometry(((.101, .103), (.899, .103), (.899, .897), (.101, .897)), 1., False)

    def test_one_pixel_gaps_gain_contrast_without_darker_ink(self):
        image = np.full((200, 260, 3), 230, np.uint8)
        for x in range(30, 230, 4):
            image[30:170, x:x+3] = 60
        linear = geometry._planar_straighten(image, self.crop(), cv.INTER_LINEAR)
        raw_cubic = geometry._planar_straighten(image, self.crop(), cv.INTER_CUBIC)
        current = geometry._planar_straighten(image, self.crop())
        self.assertEqual(current.shape, linear.shape)
        line = linear[linear.shape[0]//2, 20:-20, 0].astype(float)
        gaps = (line[1:-1] > line[:-2]) & (line[1:-1] >= line[2:])
        current_line = current[current.shape[0]//2, 21:-21, 0].astype(float)
        self.assertGreater(np.count_nonzero(gaps), 30)
        self.assertGreater(np.mean(current_line[gaps]-line[1:-1][gaps]), 12)
        self.assertTrue(np.all(current_line[gaps] >= line[1:-1][gaps]))
        self.assertLess(raw_cubic[30:-30, 30:-30].min(), 60)
        self.assertGreaterEqual(current.min(), 60)
        self.assertLessEqual(current.max(), 230)

    def test_faint_strokes_and_color_stay_in_their_source_range(self):
        paper = np.array((230, 225, 220), np.uint8)
        for ink in (np.array((205, 200, 195), np.uint8), np.array((160, 35, 40), np.uint8)):
            with self.subTest(ink=ink.tolist()):
                image = np.full((200, 260, 3), paper, np.uint8)
                for x in range(30, 230, 5):
                    image[30:170, x:x+2] = ink
                current = geometry._planar_straighten(image, self.crop())
                linear = geometry._planar_straighten(image, self.crop(), cv.INTER_LINEAR)
                self.assertTrue(np.all(current >= ink))
                self.assertTrue(np.all(current <= paper))
                mass = (paper.astype(float)-current).sum(axis=(0, 1))
                reference = (paper.astype(float)-linear).sum(axis=(0, 1))
                self.assertTrue(np.all(mass > .9*reference))
                self.assertTrue(np.all(mass < 1.1*reference))
                if ink[0] > ink[1]+30:
                    self.assertTrue(np.all(current[:, :, 0] >= current[:, :, 1]))

    def test_local_limits_reject_ringing_from_outside_a_white_gap(self):
        image = np.full((16, 16, 3), (220, 230, 240), np.uint8)
        image[:, 6] = (25, 75, 125)
        x = np.array([[7.25, 8.25, -10., 1e20]], np.float32)
        y = np.full_like(x, 7.25)
        cubic = cv.remap(image, x, y, cv.INTER_CUBIC,
                         borderMode=cv.BORDER_CONSTANT, borderValue=(255,)*3)
        self.assertTrue(np.any(cubic[0, 0] > image[7, 7]))
        result = geometry._bound_sample(image, cubic, x, y)
        np.testing.assert_array_equal(result[0, :2], np.tile(image[7, 7], (2, 1)))
        self.assertTrue(np.all(result[0, 2:] == 255))

    def test_identity_and_quarter_turns_preserve_photo_pixels(self):
        photo = np.random.default_rng(17).integers(0, 256, (117, 193, 3), dtype=np.uint8)
        for turns in range(4):
            with self.subTest(turns=turns):
                current = geometry._planar_straighten(photo, Geometry(None, 1., False, turns=turns))
                np.testing.assert_array_equal(current, np.rot90(photo, turns))

    def test_homography_and_composed_paths_limit_coordinate_band_memory(self):
        image = np.full((700, 2400, 3), 230, np.uint8)
        calls = []
        bound = geometry._bound_sample
        def inspect_band(rgb, sampled, x, y):
            calls.append(x.size)
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(x.shape, sampled.shape[:2])
            self.assertLessEqual(x.size, 400_000)
            return bound(rgb, sampled, x, y)
        for angle in (0., 1.3):
            calls.clear()
            geom = Geometry(self.crop().corners, 1., False, angle=angle)
            with mock.patch.object(geometry, '_bound_sample', side_effect=inspect_band):
                current = geometry._planar_straighten(image, geom)
            self.assertGreater(len(calls), 1)
            self.assertEqual(sum(calls), current.shape[0]*current.shape[1])
            self.assertTrue(np.all(current[50:-50, 50:-50] == 230))


if __name__ == '__main__':
    main()
