"""Local range, generated fine print, padding and band-memory checks."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import geometry as gm
from core.model import Geometry
from core.table_geometry import Rule, TableMesh


class BoundedResamplingTests(unittest.TestCase):
    @staticmethod
    def fine_print():
        # Runtime-only synthetic test content. Real-photo comparisons stay in
        # local outputs; no user document or photo is a distributable fixture.
        image = Image.new('RGB', (480, 108), (220, 220, 220))
        font_path = Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts/simsun.ttc'
        if font_path.is_file():
            font = ImageFont.truetype(str(font_path), 22)
            draw = ImageDraw.Draw(image)
            for y, text in ((7, '扫描细字验证 示例说明 清晰表格 12345'),
                            (39, 'Fine print sampling 0123456789 8BMR'),
                            (71, '独立测试字形 保留窄缝 对齐页面 67890')):
                draw.text((8, y), text, font=font, fill=(40, 40, 40))
            return np.asarray(image).copy()
        # Keep the numerical regression runnable without Windows CJK fonts.
        result = np.asarray(image).copy()
        for y in (25, 57, 89):
            cv.putText(result, 'Fine print B8MR 0123456789', (8, y),
                       cv.FONT_HERSHEY_SIMPLEX, .65, (40, 40, 40), 1, cv.LINE_AA)
        return result

    @staticmethod
    def fractional_crop(image):
        h, w = image.shape[:2]
        points = ((.35, .45), (w-2.65, .45), (w-2.65, h-2.55), (.35, h-2.55))
        return Geometry(tuple((x/(w-1), y/(h-1)) for x, y in points), 1., False)

    def test_final_perspective_respects_each_local_camera_range(self):
        image = self.fine_print()
        geometry = self.fractional_crop(image)
        current = gm._planar_straighten(image, geometry)
        cubic = gm._planar_straighten(image, geometry, cv.INTER_CUBIC)
        matrix, (width, height) = gm._perspective_map(image.shape, geometry.corners)
        y, x = np.indices((height, width), dtype=np.float32)
        points = cv.perspectiveTransform(np.dstack((x, y)), np.linalg.inv(matrix))
        x, y = np.floor(points).transpose(2, 0, 1)
        # Independent range oracle: extrema of each source cell, looked up
        # without interpolating the extrema themselves.
        cell = np.ones((2, 2), np.uint8)
        low = cv.erode(image, cell, anchor=(0, 0), borderType=cv.BORDER_CONSTANT, borderValue=(255,)*3)
        high = cv.dilate(image, cell, anchor=(0, 0), borderType=cv.BORDER_CONSTANT, borderValue=(255,)*3)
        low, high = (cv.remap(v, x, y, cv.INTER_NEAREST) for v in (low, high))
        self.assertTrue(np.any((cubic < low) | (cubic > high)))
        self.assertTrue(np.all((current >= low) & (current <= high)))
        self.assertEqual(current.shape, cubic.shape)

    def test_small_character_gaps_survive_without_linear_averaging(self):
        image = self.fine_print()
        geometry = self.fractional_crop(image)
        current = cv.cvtColor(gm._planar_straighten(image, geometry), cv.COLOR_RGB2GRAY).astype(float)
        linear = cv.cvtColor(gm._planar_straighten(image, geometry, cv.INTER_LINEAR), cv.COLOR_RGB2GRAY).astype(float)
        contrasts = []
        # Fix gap and flanking stroke locations using the linear reference.
        # Limit each side to 4 pixels: broad inter-word whitespace does not count.
        for reference, candidate in ((linear, current), (linear.T, current.T)):
            for row, line in enumerate(reference):
                for x in range(4, len(line)-4):
                    if not (line[x] > line[x-1] and line[x] >= line[x+1]):
                        continue
                    left = x-4+int(line[x-4:x].argmin())
                    right = x+1+int(line[x+1:x+5].argmin())
                    if min(line[x]-line[left], line[x]-line[right]) < 40:
                        continue
                    contrasts.append((line[x]-(line[left]+line[right])/2,
                                      candidate[row, x]-(candidate[row, left]+candidate[row, right])/2))
        contrasts = np.asarray(contrasts)
        self.assertGreater(len(contrasts), 200)
        self.assertGreater(contrasts[:, 1].mean(), contrasts[:, 0].mean()*1.08)
        self.assertLess(abs((255-current).sum()/(255-linear).sum()-1), .025)

    def test_white_padding_is_part_of_local_bounds(self):
        image = np.array([[[30, 70, 120], [90, 110, 150]],
                          [[80, 120, 160], [110, 150, 190]]], np.uint8)
        x = np.float32([[-200, -1.3, -.4, 0, .3, 1.4, 2, 200]])
        y = np.float32([[.4, .4, .4, -.4, .3, 1.4, .3, .3]])
        sampled = cv.remap(image, x, y, cv.INTER_CUBIC,
                           borderMode=cv.BORDER_CONSTANT, borderValue=(255,)*3)
        actual = gm._bound_sample(image, sampled, x, y)
        for j in range(x.shape[1]):
            pixels = []
            for dy in (0, 1):
                for dx in (0, 1):
                    xx, yy = int(np.floor(x[0, j]))+dx, int(np.floor(y[0, j]))+dy
                    pixels.append(image[yy, xx] if 0 <= xx < 2 and 0 <= yy < 2 else (255,)*3)
            pixels = np.asarray(pixels)
            self.assertTrue(np.all(actual[0, j] >= pixels.min(axis=0)))
            self.assertTrue(np.all(actual[0, j] <= pixels.max(axis=0)))
        self.assertTrue(np.all(actual[0, [0, 1, 6, 7]] == 255))

    def test_perspective_and_mesh_bounds_stay_within_one_band(self):
        image = np.full((320, 2400, 3), 255, np.uint8)
        quad = ((.001, .001), (.999, .001), (.999, .999), (.001, .999))
        rows = tuple(Rule(y, 0., 1., (y, y+.002, y)) for y in (.2, .5, .8))
        mesh = TableMesh(rows, ())
        bound = gm._bound_sample
        for table in (None, mesh):
            bands = []
            def checked(rgb, sampled, x, y):
                bands.append(x.shape)
                self.assertLessEqual(x.size, 400_000)
                self.assertLessEqual(x.shape[0], 192)
                return bound(rgb, sampled, x, y)
            with self.subTest(mesh=table is not None), patch.object(gm, '_bound_sample', checked):
                result = gm._planar_straighten(image, Geometry(quad, 1., False, mesh=table))
            self.assertGreater(len(bands), 1)
            self.assertTrue(np.all(result == 255))


if __name__ == '__main__':
    unittest.main()
