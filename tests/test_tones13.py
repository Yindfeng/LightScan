import unittest

import cv2 as cv
import numpy as np

from core.enhance import enhance


class ScanToneTests(unittest.TestCase):
    def test_continuous_gray_photo_has_separate_shadow_midtone_and_highlight(self):
        # A synthetic continuous-tone print beside a ruled, empty cell. The
        # photograph must not become a second illumination field inside the page.
        sheet = np.full((840, 620, 3), 240, np.uint8)
        y, x = np.mgrid[:180, :134]
        middle = np.clip((x-45)/24, 0, 1)
        bright = np.clip((x-92)/28, 0, 1)
        ramp = 45 + 80*middle + 70*bright + 7*np.sin(y/8)
        sheet[120:300, 359:493] = np.uint8(ramp)[:, :, None]
        cv.rectangle(sheet, (62, 330), (453, 505), (50, 50, 50), 3)
        shadow = .64 + .30*np.linspace(0, 1, 620)
        shaded = np.uint8(sheet * shadow[None, :, None])
        for scale in (1., 1.65):
            with self.subTest(scale=scale):
                photo = cv.resize(shaded, None, fx=scale, fy=scale, interpolation=cv.INTER_LINEAR)
                result = cv.resize(enhance(photo), (620, 840), interpolation=cv.INTER_AREA)[:, :, 0]
                dark, mid, light = [result[128:292, x0:x1] for x0, x1 in
                                    [(366, 386), (436, 449), (482, 488)]]
                self.assertLess(np.median(dark), 55)
                self.assertGreater(np.percentile(dark, 95)-np.percentile(dark, 5), 8)
                self.assertTrue(105 < np.median(mid) < 164)
                self.assertTrue(175 < np.median(light) < 239)
                self.assertGreater(np.percentile(result[350:495, 85:440], 1), 248)
                self.assertLess(np.median(result[329:332, 95:437]), 80)

    def test_colored_ink_contrast_and_black_signature_survive_shadow_removal(self):
        sheet = np.full((640, 560, 3), (224, 221, 220), np.uint8)
        red, blue, black = (159, 80, 82), (68, 85, 160), (55, 55, 55)
        cv.circle(sheet, (142, 410), 73, red, 5, cv.LINE_AA)
        cv.line(sheet, (115, 392), (169, 423), red, 3, cv.LINE_AA)
        cv.line(sheet, (120, 438), (185, 388), black, 2, cv.LINE_AA)
        cv.line(sheet, (246, 255), (380, 290), blue, 3, cv.LINE_AA)
        shadow = .69 + .21*np.linspace(0, 1, 560)
        source = np.uint8(sheet * shadow[None, :, None])
        out = enhance(source)
        for stroke, dominant, other in ((red, 0, 1), (blue, 2, 0)):
            mask = np.all(sheet == stroke, axis=2)
            before = np.median(source[mask], axis=0)
            after = np.median(out[mask], axis=0)
            self.assertGreater(after[dominant]-after[other], 1.2*(before[dominant]-before[other]))
        self.assertLess(np.median(out[np.all(sheet == black, axis=2)]), 65)
        self.assertGreater(np.percentile(out[160:200], 1), 248)

    def test_smooth_edge_shadow_with_crossing_ink_and_edge_registration_mark(self):
        sheet = np.full((640, 560, 3), 216, np.uint8)
        cv.line(sheet, (505, 336), (559, 318), (110, 110, 110), 2, cv.LINE_AA)
        cv.line(sheet, (553, 379), (559, 370), (144, 32, 40), 2, cv.LINE_AA)
        sheet[118:183, 554:] = 154
        y, x = np.mgrid[:640, :560]
        fold = np.exp(-((559-x)/6.5)**2 - ((y-329)/81)**4)
        source = np.uint8(sheet * (1-.27*fold[:, :, None]))
        result = enhance(source)
        self.assertGreater(np.median(result[278:305, -2:, 0]), 245)
        self.assertLess(np.median(result[144:156, -3:, 0]), 211)
        crossing = np.all(sheet == 110, axis=2) & (x > 550)
        self.assertLess(np.median(result[crossing]), 142)
        colored = np.all(sheet == (144, 32, 40), axis=2)
        red = np.median(result[colored], axis=0)
        self.assertGreater(red[0]-red[1], 65)


if __name__ == "__main__":
    unittest.main()
