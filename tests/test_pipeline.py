"""Run from the source directory with python -m unittest discover -s tests -v."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
import pymupdf as pdf

from core.enhance import enhance, process
from core.export import KINDS, ExportError, destinations, export, fingerprint
from core.geometry import analyze, detect, straighten, valid_quad
from core.jobs import Control, import_job
from core.model import Geometry, Page, Settings, placement
from core.sources import inspect, read_rgb
from core.scanning import analyze as analyze_scan


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        page = np.full((800, 560, 3), 242, np.uint8)
        for y in range(95, 690, 35):
            cv.putText(page, "Office document 2026", (45, y), cv.FONT_HERSHEY_SIMPLEX, .78, (35, 35, 35), 2, cv.LINE_AA)
        cv.circle(page, (424, 680), 45, (199, 32, 47), 5)
        self.paper = page
        self.corners = np.float32([[95, 77], [606, 122], [652, 804], [51, 831]])
        hom = cv.getPerspectiveTransform(np.float32([[0, 0], [559, 0], [559, 799], [0, 799]]), self.corners)
        photo = cv.warpPerspective(page, hom, (720, 890), borderValue=(91, 75, 57))
        photo = np.uint8(photo * np.linspace(.60, 1., 720)[None, :, None])
        self.photo = self.dir/"照片2.jpg"
        Image.fromarray(photo).save(self.photo, quality=95)
        self.page = Page(inspect(self.photo)[0], 0)

    def native(self):
        path = self.dir/"数字材料.pdf"
        with pdf.open() as doc:
            pg = doc.new_page(width=400, height=550)
            pg.insert_text((40, 65), "Vector original 2026")
            pg.draw_rect(pdf.Rect(40, 100, 100, 180), color=(1, 0, 0), fill=(1, 0, 0))
            pg.set_rotation(90)
            pg = doc.new_page(width=300, height=400)
            pg.insert_image(pg.rect, filename=str(self.photo))
            doc.save(path)
        return [Page(s, i+1) for i, s in enumerate(inspect(path))]

    def run_export(self, pages, name="out", kind=KINDS[0], **kwargs):
        base = self.dir/name
        targets = destinations(base, len(pages), kind)
        return export(pages, base, kind, {p: fingerprint(p) for p in targets},
                      [p.source for p in pages], **kwargs)

    def test_corners_and_fallback(self):
        rgb = read_rgb(self.page.source)
        g = detect(rgb)
        self.assertFalse(g.review)
        actual = np.array(g.corners)*[719, 889]
        self.assertLess(np.max(np.linalg.norm(actual-self.corners, axis=1)), 12)
        neutral = np.full_like(rgb, 239)
        cv.rectangle(neutral, (130, 150), (560, 800), (45, 45, 45), 3)
        fallback = detect(neutral)
        self.assertIsNone(fallback.corners)
        self.assertTrue(fallback.review)
        self.assertFalse(valid_quad(((0, 0), (1, 1), (1, 0), (0, 1))))

    def test_shadow_ink_and_color(self):
        shaded = np.uint8(self.paper*np.linspace(.6, 1., 560)[None, :, None])
        result = enhance(shaded)
        self.assertGreaterEqual(np.percentile(result[15:55, :, 0], 5), 249)
        colored = self.paper[:, :, 0].astype(int)-self.paper[:, :, 1] > 80
        difference = result.astype(int)-shaded.astype(int)
        self.assertLess(np.mean(np.abs(difference[colored])), 8)
        ink = self.paper[:, :, 0] < 45
        self.assertLess(np.median(result[ink]), 70)

    def test_fine_lines_and_light_handwriting(self):
        sheet = np.full((520, 700, 3), 210, np.uint8)
        cv.line(sheet, (40, 180), (660, 180), (145, 145, 145), 1)
        cv.line(sheet, (120, 250), (400, 340), (160, 160, 160), 2)
        illumination = np.linspace(.69, 1., sheet.shape[1])[None, :, None]
        result = enhance(np.uint8(sheet*illumination))
        self.assertGreaterEqual(np.min(result[100, 60:640]), 247)
        self.assertLess(np.percentile(result[180, 60:640], 95), 212)
        self.assertLess(np.median(result[295:297, 259:262]), 221)

    def test_native_scan_and_paper(self):
        native, scan = self.native()
        self.assertEqual([native.source.kind, scan.source.kind], ["native", "scan"])
        out = self.run_export([self.page, native, scan])[0]
        with pdf.open(out) as doc:
            self.assertEqual(len(doc), 3)
            self.assertIn("Vector original", doc[1].get_text())
            self.assertFalse(doc[1].get_images())
            self.assertTrue(doc[1].get_drawings())
            self.assertAlmostEqual(doc[0].rect.height*25.4/72, 297, places=2)
            self.assertAlmostEqual(doc[1].rect.width*25.4/72, 297, places=2)
            # Check the embedded final JPEG against the full-resolution processed pixels.
            pic = doc.extract_image(doc[0].get_images()[0][0])["image"]
            import io
            embedded = np.asarray(Image.open(io.BytesIO(pic)).convert("RGB"))
            g = analyze_scan(read_rgb(self.page.source, 1500), self.page)
            expected = process(read_rgb(self.page.source), self.page, g)
            self.assertEqual(embedded.shape, expected.shape)
            self.assertLess(np.mean(np.abs(embedded.astype(float)-expected)), 3.5)

    def test_image_layout_modes(self):
        g = Geometry(None, 1, False)
        p = replace(self.page, settings=Settings(dpi=150, paper="自定义", custom=(100, 145), margin=8))
        for kind in KINDS[2:]:
            path = self.run_export([p], "扫描稿", kind, geoms={p.uid: g})[0]
            with Image.open(path) as im:
                self.assertEqual(im.size, (591, 856))
                self.assertGreater(min(im.getpixel((0, 0))), 245)
        for paper in ("A3", "A5", "Letter", "原始尺寸"):
            p = replace(p, settings=replace(p.settings, paper=paper, direction="纵向"))
            (w, h), (_, _, iw, ih) = placement(p, 1.8)
            self.assertLess(w, h)
            self.assertAlmostEqual(iw/ih, 1.8)
        self.assertEqual(len(self.run_export([p, p], "页", KINDS[1])), 2)

    def test_size_limit_and_source_safety(self):
        p = self.page
        original = self.photo.read_bytes()
        with self.assertRaises(ExportError):
            self.guard_original()
        good = self.run_export([p])[0]
        before = good.read_bytes()
        with self.assertRaises(ExportError):
            self.run_export([p], target_mb=.001)
        self.assertEqual(good.read_bytes(), before)
        cap = len(before)*.90/1e6
        out = self.run_export([p], target_mb=cap)[0]
        self.assertLessEqual(out.stat().st_size, cap*1e6)
        self.assertEqual(self.photo.read_bytes(), original)
        self.assertFalse(list(self.dir.glob(".lightscan-*")))

    def test_manual_crop_and_rotation(self):
        q = tuple(map(tuple, self.corners/[719, 889]))
        page = replace(self.page, corners=q)
        source = read_rgb(page.source)
        g = analyze(source, page)
        self.assertEqual(g.corners, q)
        result = process(source, page, g)
        rotated = process(source, replace(page, rotation=1), g)
        self.assertEqual(rotated.shape, np.rot90(result, -1).shape)
        a = straighten(source, g, 1)
        self.assertTrue(np.array_equal(a, np.rot90(straighten(source, g, 0), -1)))

    def test_cancel_and_concurrent_destination_change(self):
        p = self.page
        control = Control()
        control.cancel.set()
        from core.jobs import Cancelled
        with self.assertRaises(Cancelled):
            self.run_export([p], checkpoint=control.check)
        self.assertFalse((self.dir/"out.pdf").exists())
        dest = self.dir/"out.pdf"
        dest.write_bytes(b"Existing document")
        with self.assertRaises(ExportError):
            export([p], dest, KINDS[0], {dest: None}, [p.source])
        self.assertEqual(dest.read_bytes(), b"Existing document")

    def guard_original(self):
        from core.export import guard
        guard([self.photo], [self.page.source])

    def test_multiframe_failure_isolation(self):
        picture = Image.fromarray(self.paper)
        picture.save(self.dir/"材料10.tif", save_all=True, append_images=[picture])
        (self.dir/"坏文件.png").write_bytes(b"broken")
        sources, errors, inputs = import_job([self.dir], Control())
        self.assertEqual(len(sources), 3)
        self.assertIn((self.dir/"坏文件.png").resolve(), inputs)
        self.assertEqual(len(errors), 1)
        self.assertEqual([p.index for p in sources if p.path.suffix == ".tif"], [0, 1])


if __name__ == "__main__":
    unittest.main()

