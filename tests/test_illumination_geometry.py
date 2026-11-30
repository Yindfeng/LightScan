"""Mixed illumination and straight-line preservation through the normal scan path."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from core.enhance import enhance, process
from core.geometry import analyze
from core.model import Geometry


class MixedLightingTests(unittest.TestCase):
    def test_both_sides_of_a_colored_shadow_preserve_ink_and_tinted_panel(self):
        h, w = 610, 490
        y, x = np.mgrid[:h, :w]
        sheet = np.full((h, w, 3), 231, np.uint8)
        red, blue, pencil, panel = (154, 70, 66), (56, 76, 153), (179,)*3, (201, 230, 250)
        cv.circle(sheet, (104, 325), 63, red, 5, cv.LINE_AA)
        cv.line(sheet, (48, 354), (166, 285), blue, 4, cv.LINE_AA)
        cv.line(sheet, (237, 362), (386, 393), pencil, 2, cv.LINE_AA)
        cv.rectangle(sheet, (317, 130), (401, 227), panel, -1)
        blank = np.all(sheet == 231, axis=2)
        for mix in (x > .53*w, np.clip(.07 + .69*x/w + .35*y/h, 0, 1)):
            fraction = mix[:, :, None].astype(float)
            tint = (1-fraction)*[1.16, 1., .79] + fraction*[.82, 1., 1.19]
            light = (.44 + .47*y/h + .08*x/w)[:, :, None]
            result = enhance(np.uint8(np.clip(sheet*light*tint, 0, 255)))
            self.assertGreater(np.percentile(result[blank].min(axis=1), 1), 248)
            self.assertLess(np.percentile(np.ptp(result[blank], axis=1), 99), 5)
            for color, high, low, limit in ((red, 0, 1, 60), (blue, 2, 0, 60), (panel, 2, 0, 28)):
                typical = np.median(result[np.all(sheet == color, axis=2)], axis=0)
                self.assertGreater(typical[high]-typical[low], limit)
            self.assertLess(np.median(result[np.all(sheet == pencil, axis=2)]), 195)

    def test_curved_model_interior_cannot_bend_photographed_straight_rules(self):
        rgb = np.full((640, 520, 3), 190, np.uint8)
        for y in range(120, 500, 43):
            cv.line(rgb, (82, y), (435, y), (55,)*3, 2)
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 45))
        waviness = .045*np.sin(2*np.pi*u)*np.sin(np.pi*v)
        surface = np.float32(np.stack((.04 + .92*u, .03 + .94*v + waviness), axis=-1))
        page = SimpleNamespace(native=False, corners=None, source=SimpleNamespace(kind="image"), rotation=0)
        with patch("core.geometry.detect", return_value=Geometry(None, 0., True)), \
             patch("core.geometry.visible_edges", return_value=None), \
             patch("core.geometry.detect_surface", return_value=surface), \
             patch("core.geometry.orientation", return_value=0):
            geom = analyze(rgb, page)
        self.assertIsNone(geom.surface)
        result = process(rgb, page, geom)[:, :, 0]
        dark = result[:, result.shape[1]//4:3*result.shape[1]//4] < 100
        self.assertGreaterEqual(np.count_nonzero(dark.mean(axis=1) > .98), 8)
