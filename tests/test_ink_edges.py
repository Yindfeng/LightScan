"""Keep stroke contrast and spaces, rather than making every glyph darker."""
import unittest

import numpy as np

from core.enhance import enhance, paper_fields
from core.restoration import apply_lighting


class InkEdgeTests(unittest.TestCase):
    def test_midtones_are_not_crushed_to_black_and_faint_strokes_stay_thin(self):
        image = np.full((640, 520, 3), 173, np.uint8)
        # A camera-sharpened dark stroke: dark rims surrounding a gray core.
        image[180:187, 70:450] = 60
        image[182:185, 70:450] = 90
        # A nearby light pencil line must remain light, visible and thin.
        image[280:282, 70:450] = 158
        fields = paper_fields(image)
        self.assertLess(fields[183, 200, 1], 10)
        result = enhance(image)
        core = result[183, 100:420, 0].astype(float)
        # Midtones are antialiased stroke coverage as well as solid ink. The
        # removed black-end curve collapsed this range and thickened small type.
        self.assertGreater(np.median(core), 40)
        self.assertLess(np.median(core), 110)
        self.assertGreater(np.median(result[280, 100:420, 0]), 200)
        self.assertLess(np.median(result[280, 100:420, 0]), 250)
        self.assertTrue(np.all(result[277, 100:420] == 255))
        self.assertTrue(np.all(result[285, 100:420] == 255))
        self.assertTrue(np.all(result[170, 100:420] == 255))
        self.assertTrue(np.all(result[197, 100:420] == 255))

    def test_exposure_limit_cannot_follow_individual_strokes(self):
        image = np.full((540, 420, 3), 180, np.uint8)
        image[80:160, 30:45] = 75
        image[230:290, 60:365] = 75
        image[250:260, 75:350] = 120
        image[400:410, 40:60] = 250
        gain = np.full((12, 10, 3), 1.8, np.float32)
        corrected = apply_lighting(image, gain)
        # A constant light field must remain constant even at wide letter cores,
        # thin edges, and a processing-band seam. No local exposure halos.
        expected = np.rint(image.astype(np.float32)*(252/250)).astype(np.uint8)
        np.testing.assert_array_equal(corrected, expected)
        self.assertLessEqual(corrected.max(), 252)

    def test_uniform_model_gain_does_not_change_letter_contrast(self):
        image = np.full((540, 420, 3), 180, np.uint8)
        image[150:160, 60:350] = 75
        image[151:159, 65:345] = 105
        image[255:257, 60:350] = 154
        model = apply_lighting(image, np.full((12, 10, 3), 2., np.float32))
        before, after = enhance(image), enhance(model)
        # The paper renderer normalizes global exposure. Fine writing should
        # not gain a second outline merely because the model was available.
        self.assertLess(np.abs(before.astype(float)-after.astype(float)).mean(), .3)
        self.assertLess(np.max(np.abs(before[140:170].astype(float)-after[140:170])), 4)


if __name__ == "__main__":
    unittest.main()
