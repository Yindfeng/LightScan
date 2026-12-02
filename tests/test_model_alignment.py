"""A learned mesh must improve observed writing and keep source-resolution detail."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from core.geometry import analyze, straighten
from core.model import Geometry
from core.surface import (content_supports_dewarp, detect_surface,
                          rectify, valid_surface)


class ModelAlignmentTests(unittest.TestCase):
    @staticmethod
    def document(scale=1):
        h, w = 800*scale, 640*scale
        paper = np.full((h, w, 3), 220, np.uint8)
        for y in range(120, 701, 70):
            cv.putText(paper, 'Document alignment text 12345', (62*scale, y*scale),
                       cv.FONT_HERSHEY_SIMPLEX, .64*scale, (35,)*3, scale, cv.LINE_AA)
        # A colored edge mark tests full-page support rather than only central text.
        cv.circle(paper, (0, 0), 5*scale, (170, 35, 45), -1)
        yy, xx = np.indices((h, w), dtype=np.float32)
        v = yy/(h-1)
        for _ in range(12):
            v = yy/(h-1)-.027*np.sin(2*np.pi*xx/(w-1))*np.sin(np.pi*v)
        bent = cv.remap(paper, xx, v*(h-1), cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 45))
        mesh = np.float32(np.stack((u, v+.027*np.sin(2*np.pi*u)*np.sin(np.pi*v)), axis=-1))
        return paper, bent, mesh

    @staticmethod
    def page(kind='image'):
        return SimpleNamespace(native=False, corners=None, source=SimpleNamespace(kind=kind), rotation=0)

    def test_curved_text_accepts_mesh_and_reuses_it_at_original_resolution(self):
        _, original, mesh = self.document(2)
        preview = cv.resize(original, (640, 800), interpolation=cv.INTER_AREA)
        frame = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
        with patch('core.geometry.detect', return_value=Geometry(frame, .97, False)), \
             patch('core.geometry.orientation', return_value=0), \
             patch('core.geometry.detect_surface', return_value=mesh) as model:
            geometry = analyze(preview, self.page())
        self.assertIsNotNone(geometry.surface)
        self.assertEqual(model.call_count, 1)
        with patch('core.surface.infer', side_effect=AssertionError('export must reuse geometry')):
            result = straighten(original, geometry, 0)
        self.assertGreaterEqual(result.shape[0], original.shape[0])
        self.assertGreaterEqual(result.shape[1], original.shape[1])
        self.assertTrue(content_supports_dewarp(original, result))
        np.testing.assert_array_equal(result[0, 0], original[0, 0])

    def test_straight_writing_and_single_stroke_never_enable_dense_warp(self):
        paper, _, mesh = self.document()
        self.assertFalse(content_supports_dewarp(paper, rectify(paper, mesh)))
        sparse = np.full_like(paper, 220)
        cv.putText(sparse, 'Signature', (80, 300), cv.FONT_HERSHEY_SCRIPT_SIMPLEX,
                   2., (25,)*3, 2, cv.LINE_AA)
        for image in (paper, sparse):
            with patch('core.geometry.orientation', return_value=0), \
                 patch('core.geometry.detect_surface', side_effect=AssertionError('no curvature evidence')):
                geometry = analyze(image, self.page('scan'))
            self.assertIsNone(geometry.surface)

    def test_a_better_body_cannot_compensate_for_bending_a_straight_header(self):
        paper, bent, mesh = self.document()
        mixed = bent.copy()
        mixed[:270] = paper[:270]
        self.assertFalse(content_supports_dewarp(mixed, rectify(mixed, mesh)))

    def test_mesh_coordinates_survive_every_camera_orientation(self):
        _, bent, mesh = self.document()
        frame = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
        for turns in (1, 2, 3):
            camera = np.ascontiguousarray(np.rot90(bent, -turns))
            with self.subTest(turns=turns), \
                 patch('core.geometry.detect', return_value=Geometry(frame, .97, False)), \
                 patch('core.geometry.orientation', return_value=turns), \
                 patch('core.geometry.detect_surface', return_value=mesh):
                geometry = analyze(camera, self.page())
            self.assertIsNotNone(geometry.surface)
            result = straighten(camera, geometry, 0)
            self.assertTrue(content_supports_dewarp(bent, result))

    def test_scanned_pdf_keeps_entire_frame_before_accepting_curved_text(self):
        _, bent, mesh = self.document()
        output = (2*mesh-1).transpose(2, 0, 1)[None]
        with patch('core.surface.infer', return_value=output), \
             patch('core.geometry.orientation', return_value=0):
            geometry = analyze(bent, self.page('scan'))
        self.assertIsNotNone(geometry.surface)
        self.assertIsNone(geometry.corners)
        self.assertIsNone(geometry.outline)
        self.assertTrue(np.all(geometry.surface[0, :, 1] == 0))
        self.assertTrue(np.all(geometry.surface[-1, :, 1] == 1))
        self.assertTrue(np.all(geometry.surface[:, 0, 0] == 0))
        self.assertTrue(np.all(geometry.surface[:, -1, 0] == 1))
        result = straighten(bent, geometry, 0)
        np.testing.assert_array_equal(result[0, 0], bent[0, 0])
        self.assertTrue(content_supports_dewarp(bent, result))

    def test_folded_or_inset_model_cannot_replace_an_existing_pdf_frame(self):
        _, bent, mesh = self.document()
        folded = mesh.copy()
        folded[20, 15] = folded[21, 16]
        self.assertFalse(valid_surface(folded))
        for bad in (folded, .15+.7*mesh):
            output = (2*bad-1).transpose(2, 0, 1)[None]
            with patch('core.surface.infer', return_value=output):
                self.assertIsNone(detect_surface(bent, preserve_frame=True))


if __name__ == '__main__':
    unittest.main()
