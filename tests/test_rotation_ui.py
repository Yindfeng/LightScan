import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from concurrent.futures import Future
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from core.jobs import PreviewData, preview_job
from core.model import Geometry, Page
from core.sources import inspect
from ui.window import Window


class RotationUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Window()
        self.window.timer.stop()
        # Asymmetric fine detail makes direction errors and resampling visible.
        self.rgb = np.arange(61 * 47 * 3, dtype=np.uint8).reshape(61, 47, 3)
        self.source = self.window.cache / "rotation-source.png"
        Image.fromarray(self.rgb).save(self.source)
        source = inspect(self.source)[0]
        self.window.pages = [Page(source, i, rotation=r) for i, r in enumerate((0, 1, 3))]
        self.window.refresh()
        self.select(0, 2)

    def tearDown(self):
        self.window.pending.clear()
        self.window.close()

    def select(self, *indices):
        self.window.list.clearSelection()
        for i in indices:
            self.window.list.item(i).setSelected(True)
        self.window.status()

    def rotations(self):
        return [p.rotation for p in self.window.pages]

    def test_menu_turns_apply_to_selection_and_undo_as_one_change(self):
        original = list(self.window.pages)
        clockwise, counterclockwise, half_turn = self.window.rotation_actions
        self.assertEqual([a.text() for a in self.window.edit_btn.menu().actions()[:3]],
                         ["顺时针 90°", "逆时针 90°", "旋转 180°"])
        clockwise.trigger()
        self.assertEqual(self.rotations(), [1, 1, 0])
        counterclockwise.trigger()
        self.assertEqual(self.window.pages, original)
        # Even an explicit checked signal must not become the turn count.
        half_turn.setCheckable(True)
        half_turn.trigger()
        self.assertEqual(self.rotations(), [2, 1, 1])
        self.window.undo()
        self.assertEqual(self.window.pages, original)
        self.window.redo()
        self.assertEqual(self.rotations(), [2, 1, 1])
        self.assertEqual(self.window.selected(), {original[0].uid, original[2].uid})

    def test_context_menu_reuses_the_same_rotation_actions(self):
        captured = []

        def inspect_menu():
            menu = self.app.activePopupWidget()
            if isinstance(menu, QMenu):
                captured.extend(menu.actions())
                menu.close()

        QTimer.singleShot(0, inspect_menu)
        self.window.context(QPoint(4, 4))
        for action in self.window.rotation_actions:
            self.assertIn(action, captured)

    def test_shortcuts_work_at_minimum_window_size(self):
        self.window.resize(740, 480)
        self.window.show()
        self.window.activateWindow()
        self.window.list.setFocus()
        self.app.processEvents()
        QTest.keyClick(self.window.list, Qt.Key_R, Qt.ControlModifier)
        self.assertEqual(self.rotations(), [1, 1, 0])
        QTest.keyClick(self.window.list, Qt.Key_R, Qt.ControlModifier | Qt.ShiftModifier)
        self.assertEqual(self.rotations(), [0, 1, 3])
        QTest.keyClick(self.window.list, Qt.Key_R, Qt.ControlModifier | Qt.AltModifier)
        self.assertEqual(self.rotations(), [2, 1, 1])
        self.assertTrue(self.window.edit_btn.isVisible())
        self.assertLessEqual(self.window.preview_bar.minimumSizeHint().width(),
                             self.window.preview_bar.width())

    def test_crop_and_busy_states_cannot_rotate_unsaved_work(self):
        original = list(self.window.pages)
        self.window.preview.edit = True
        self.window.status()
        self.assertTrue(all(not a.isEnabled() for a in self.window.rotation_actions))
        self.window.rotate(turns=-1)
        self.assertEqual(self.window.pages, original)
        self.window.exit_crop()
        self.assertTrue(all(a.isEnabled() for a in self.window.rotation_actions))
        for flag in ("importing", "exporting"):
            setattr(self.window, flag, True)
            self.window.status()
            self.window.rotate(turns=2)
            self.assertEqual(self.window.pages, original)
            self.assertTrue(all(not a.isEnabled() for a in self.window.rotation_actions))
            setattr(self.window, flag, False)
        self.select()
        self.window.rotate(turns=1)
        self.assertEqual(self.window.pages, original)
        self.assertFalse(self.window.undo_stack)

    def test_turn_during_first_preview_waits_for_geometry(self):
        page = self.window.pages[0]
        self.window.pages = [page]
        self.window.refresh()
        initial = Future()
        self.window.pending[initial] = ("preview", page)
        self.window.rotate(turns=-1)
        self.window.rotate(turns=2)
        followup = Future()
        geometry = Geometry(None, 1, False, preserve_tones=True)
        result = PreviewData(self.source, self.source, self.source, geometry, (47, 61))
        with patch.object(self.window.pool, "submit", return_value=followup) as submit:
            self.window.tick()
            submit.assert_not_called()
            initial.set_result(result)
            self.window.tick()
            submit.assert_called_once()
            args = submit.call_args.args
            self.assertIs(args[0], preview_job)
            self.assertEqual(args[1].rotation, 1)
            self.assertIs(args[4], geometry)
            self.assertIs(self.window.geometry[(page.uid, page.corners)], geometry)

    def test_repeated_turns_and_detail_read_original_without_inference(self):
        page = self.window.pages[0]
        self.window.pages = [page]
        self.window.refresh()
        geometry = Geometry(None, 1, False, preserve_tones=True)
        self.window.geometry[(page.uid, page.corners)] = geometry
        def run_job(fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

        with patch("core.jobs.analyze", side_effect=AssertionError("must reuse cached geometry")), \
             patch.object(self.window.pool, "submit", side_effect=run_job):
            for turns in (1, 2, -1):
                self.window.rotate(turns=turns)
                self.window.tick()
                self.window.tick()
                expected = np.rot90(self.rgb, -self.window.pages[0].rotation)
                result = self.window.results[self.window.pages[0].scan_key()]
                with Image.open(result.result) as image:
                    np.testing.assert_array_equal(np.asarray(image), expected)
            # Full-detail mode also passes the existing geometry, and stale
            # detail completion after a turn must not replace the current page.
            self.window.detail()
            self.window.rotate(turns=-1)
            self.window.tick()
            self.window.tick()
            self.assertEqual(self.window.preview.page, self.window.pages[0])
            self.assertEqual(self.window.preview.result.size().toTuple(), (61, 47))


if __name__ == "__main__":
    unittest.main()
