import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pymupdf as pdf
from PIL import Image

from core.enhance import process
from core.export import KINDS, export
from core.geometry import analyze, crop_cuts_ink
from core.model import Geometry, Page
from core.sources import inspect, read_rgb


class RetainPageContent(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.image = np.full((720, 560, 3), 255, np.uint8)
        self.photo = np.s_[110:340, 90:460]
        y, x = np.mgrid[:230, :370]
        self.image[self.photo] = np.stack((60+85*x/370, 35+165*y/230,
                                           95+55*np.sin(x/17)), axis=2).astype(np.uint8)
        for y, label in [(57, 'Department profile'), (400, 'Academic year'),
                         (480, 'Office document'), (540, 'Final paragraph'), (682, 'Page 17')]:
            cv.putText(self.image, label, (58, y), cv.FONT_HERSHEY_SIMPLEX, .9,
                       (30, 30, 30), 2, cv.LINE_AA)
        f = self.folder/'profile.png'
        Image.fromarray(self.image).save(f)
        self.page = Page(inspect(f)[0], 0)
        self.inset = ((90/559, 110/719), (459/559, 110/719),
                      (459/559, 339/719), (90/559, 339/719))

    def test_white_page_skips_inner_photo_crop_and_tone_mapping_through_pdf(self):
        with patch('core.geometry.detect', side_effect=AssertionError('unexpected auto-crop')), \
             patch('core.geometry.orientation', return_value=0):
            geom = analyze(read_rgb(self.page.source, 1500), self.page)
            scanned = process(self.image, self.page, geom)
            np.testing.assert_array_equal(scanned, self.image)
            output = self.folder/'scan.pdf'
            export([self.page], output, KINDS[0], {output: None}, [self.page.source.path])
        with pdf.open(output) as doc:
            pix = pdf.Pixmap(doc, doc[0].get_images()[0][0])
            rendered = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
            self.assertEqual(rendered.shape, self.image.shape)
            for region in (self.photo, np.s_[:85, :], np.s_[360:, :]):
                self.assertLess(np.abs(rendered[region].astype(float)-self.image[region]).mean(), 2)

    def test_inner_picture_with_surrounding_text_on_shaded_paper(self):
        shaded = np.uint8(self.image*np.linspace(.72, .9, 560)[None, :, None])
        wrong = Geometry(self.inset, .97, False)
        self.assertTrue(crop_cuts_ink(shaded, wrong))
        with patch('core.geometry._analyze', return_value=wrong) as locate:
            geom = analyze(shaded, self.page)
        self.assertEqual(locate.call_count, 2)
        self.assertTrue(geom.review)
        self.assertIsNone(geom.corners)
        result = process(shaded, self.page, geom)
        self.assertEqual(result.shape, shaded.shape)
        self.assertGreater(np.percentile(result[350:370], 10), 245)
        self.assertGreater(np.median(result[self.photo][:, :, 1][-35:]) -
                           float(np.median(result[self.photo][:, :, 1][:35])), 90)

    def test_written_content_outside_quad_or_outline_and_manual_override(self):
        shaded = np.uint8(self.image*.73)
        for crop in (((0, .12), (1, .12), (1, 1), (0, 1)),
                     ((0, 0), (1, 0), (1, .88), (0, .88))):
            for turns in (0, 1):
                quad = tuple((y, 1-x) for x, y in crop) if turns else crop
                frame = ((0, 0), (1, 0), (1, 1), (0, 1))
                view = np.ascontiguousarray(np.rot90(shaded, turns))
                self.assertTrue(crop_cuts_ink(view, Geometry(quad, .95, False)))
                self.assertTrue(crop_cuts_ink(view, Geometry(frame, .95, False, outline=quad)))
        manual = replace(self.page, corners=self.inset)
        with patch('core.geometry.orientation', return_value=0):
            self.assertEqual(analyze(shaded, manual).corners, self.inset)
