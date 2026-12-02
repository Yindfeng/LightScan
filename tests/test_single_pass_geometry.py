"""Content, orientation and halo checks for one-sample document alignment."""
from dataclasses import replace
import unittest

import cv2 as cv
import numpy as np

from core.geometry import straighten, warp
from core.model import Geometry
from core.table_geometry import Rule, TableMesh, flatten_table


def legacy_straighten(rgb, geom, rotation=0):
    """The former rendering sequence, retained only as a geometric reference."""
    out = warp(rgb, geom.corners, geom.grid)
    out = np.ascontiguousarray(np.rot90(out, geom.mesh_turns))
    out = flatten_table(out, geom.mesh)
    out = np.ascontiguousarray(np.rot90(out, geom.turns-geom.mesh_turns))
    if geom.angle:
        h, w = out.shape[:2]
        matrix = cv.getRotationMatrix2D((w/2, h/2), geom.angle, 1.)
        width = int(np.ceil(h*abs(matrix[0, 1])+w*abs(matrix[0, 0])))
        height = int(np.ceil(h*abs(matrix[0, 0])+w*abs(matrix[0, 1])))
        matrix[:, 2] += [(width-w)/2, (height-h)/2]
        out = cv.warpAffine(out, matrix, (width, height), borderValue=(255,)*3)
    return np.ascontiguousarray(np.rot90(out, -rotation))


class SinglePassGeometryTests(unittest.TestCase):
    @staticmethod
    def marked_page():
        image = np.full((420, 560, 3), 220, np.uint8)
        for point, color in (((130, 110), (180, 35, 40)), ((405, 150), (30, 165, 45)),
                             ((170, 330), (40, 50, 180))):
            cv.circle(image, point, 7, color, -1, cv.LINE_AA)
        return image

    @staticmethod
    def centers(image):
        centers = []
        for channel in range(3):
            other = np.delete(image.astype(float), channel, axis=2).max(axis=2)
            weights = np.maximum(image[:, :, channel].astype(float)-other-30, 0)
            y, x = np.indices(weights.shape)
            centers.append((np.sum(x*weights)/weights.sum(), np.sum(y*weights)/weights.sum()))
        return np.array(centers)

    @staticmethod
    def mesh():
        axis = np.linspace(.05, .95, 49)
        rows = tuple(Rule(y, .05, .95, tuple(y+.008*np.sin(2*np.pi*axis)*np.sin(np.pi*y)))
                     for y in (.18, .45, .73, .87))
        cols = tuple(Rule(x, .05, .95, tuple(x+.004*np.sin(2*np.pi*axis)*np.sin(np.pi*x)))
                     for x in (.16, .48, .82))
        return TableMesh(rows, cols)

    def test_all_quarter_turns_keep_canvas_and_marker_positions(self):
        image = self.marked_page()
        quad = ((.03, .04), (.96, .02), (.98, .96), (.02, .98))
        for turns in range(4):
            for angle in (0., -2.7, 1.8):
                with self.subTest(turns=turns, angle=angle):
                    geometry = Geometry(quad, 1., False, turns=turns, angle=angle)
                    old, current = legacy_straighten(image, geometry), straighten(image, geometry, 0)
                    self.assertEqual(current.shape, old.shape)
                    self.assertLess(np.max(np.linalg.norm(self.centers(current)-self.centers(old), axis=1)), .25)
                    for rotation in (1, 2, 3):
                        np.testing.assert_array_equal(straighten(image, geometry, rotation), np.rot90(current, -rotation))

    def test_composed_table_preserves_original_rule_mapping_in_all_orientations(self):
        image = self.marked_page()
        quad = ((.03, .04), (.96, .02), (.98, .96), (.02, .98))
        for mesh_turns, turns in ((0, 0), (1, 1), (1, 3), (2, 1), (3, 2)):
            for angle in (0., 1.3):
                with self.subTest(mesh_turns=mesh_turns, turns=turns, angle=angle):
                    geometry = Geometry(quad, 1., False, turns=turns, mesh_turns=mesh_turns,
                                        mesh=self.mesh(), angle=angle)
                    old, current = legacy_straighten(image, geometry), straighten(image, geometry, 0)
                    self.assertEqual(current.shape, old.shape)
                    self.assertLess(np.max(np.linalg.norm(self.centers(current)-self.centers(old), axis=1)), .3)

    def test_rotated_crop_never_recovers_colored_desktop(self):
        image = np.full((420, 560, 3), (210, 10, 190), np.uint8)
        image[90:341, 110:451] = 255
        quad = tuple((x/559, y/419) for x, y in ((110, 90), (450, 90), (450, 340), (110, 340)))
        for turns in range(4):
            geometry = Geometry(quad, 1., False, turns=turns, angle=3.7)
            self.assertTrue(np.all(straighten(image, geometry, 0) == 255))

    def test_bounded_sampling_does_not_create_dark_or_bright_text_halos(self):
        image = np.full((760, 620, 3), 220, np.uint8)
        for y in range(90, 680, 55):
            cv.putText(image, 'Clear text 123456', (70, y), cv.FONT_HERSHEY_SIMPLEX,
                       .9, (60,)*3, 1, cv.LINE_8)
        for x in range(390, 540, 17):
            cv.line(image, (x, 80), (x, 650), (60,)*3, 1)
        geometry = Geometry(((.025, .018), (.972, .043), (.963, .98), (.036, .954)),
                            1., False, angle=1.7)
        for mesh in (None, self.mesh()):
            with self.subTest(table=mesh is not None):
                geometry = replace(geometry, mesh=mesh)
                old = legacy_straighten(image, geometry)[100:-100, 100:-100, 0]
                current = straighten(image, geometry, 0)[100:-100, 100:-100, 0]
                self.assertEqual(current.shape, old.shape)
                self.assertLess(old.min(), 60)
                self.assertGreater(old.max(), 220)
                self.assertGreaterEqual(current.min(), 60)
                self.assertLessEqual(current.max(), 220)
                # Retain ink and its location; removing halos must not erase the
                # fine strokes that motivated this change.
                old_mass = np.maximum(220-old.astype(float), 0).sum()
                new_mass = np.maximum(220-current.astype(float), 0).sum()
                self.assertGreater(new_mass/old_mass, .9)


if __name__ == '__main__':
    unittest.main()
