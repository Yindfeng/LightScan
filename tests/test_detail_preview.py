"""Original-pixel previews preserve navigation while background work completes."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from concurrent.futures import Future
from dataclasses import replace
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtWidgets import QApplication

from core.jobs import PreviewData, preview_job
from core.model import Geometry, Page
from core.sources import inspect
from ui.preview import Preview, VIEWS
from ui.window import Window


class DetailPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Window()
        self.window.timer.stop()
        self.source = self.window.cache / "full.png"
        self.low = self.window.cache / "small.png"
        Image.new("RGB", (1200, 1800), (233, 240, 248)).save(self.source)
        Image.new("RGB", (600, 900), (180, 190, 200)).save(self.low)
        self.geometry = Geometry(None, 1, False, preserve_tones=True)
        source = inspect(self.source)[0]
        self.window.pages = [Page(source, i) for i in range(2)]
        self.low_data = PreviewData(self.low, self.low, self.low, self.geometry, (600, 900))
        self.full_data = PreviewData(self.source, self.source, self.low, self.geometry, (1200, 1800))
        for page in self.window.pages:
            self.window.results[page.scan_key()] = self.low_data
        self.window.refresh()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.pending.clear()
        self.window.close()

    def wheel(self, steps=8):
        preview = self.window.preview
        point = QPointF(preview.width()*.63, preview.height()*.44)
        event = QWheelEvent(point, preview.mapToGlobal(point), QPoint(), QPoint(0, 120*steps),
                            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
        self.app.sendEvent(preview, event)

    def test_wheel_loads_once_and_keeps_latest_navigation_and_comparison(self):
        future = Future()
        preview = self.window.preview
        with patch.object(self.window.pool, "submit", return_value=future) as submit:
            self.window.tick()
            submit.assert_not_called()
            self.wheel()
            self.window.tick()
            submit.assert_called_once()
            args = submit.call_args.args
            self.assertIs(args[0], preview_job)
            self.assertIs(args[4], self.geometry)
            self.assertTrue(args[5])
            for _ in range(4):
                self.window.tick()
            submit.assert_called_once()
            # Keep navigation performed while the worker is still running.
            preview.view = VIEWS[3]
            preview.split = .37
            self.wheel(1)
            preview.pan += QPointF(-42, 87)
            zoom, pan = preview.zoom, QPointF(preview.pan)
            future.set_result(self.full_data)
            self.window.tick()
            self.assertEqual(preview.result.size().toTuple(), (1200, 1800))
            self.assertEqual(preview.zoom, zoom)
            self.assertEqual(preview.pan, pan)
            self.assertEqual(preview.view, VIEWS[3])
            self.assertEqual(preview.split, .37)
            self.assertTrue(preview.full_resolution)
            for _ in range(4):
                self.window.tick()
            submit.assert_called_once()
            # The page list keeps only small preview metadata, not every full image.
            self.assertIs(self.window.results[self.window.active().scan_key()], self.low_data)

    def test_returning_to_page_does_not_accept_an_old_view_request(self):
        future = Future()
        with patch.object(self.window.pool, "submit", return_value=future):
            self.wheel()
            self.window.tick()
            revision = self.window.preview.revision
            self.window.list.setCurrentRow(1)
            self.window.list.setCurrentRow(0)
            self.assertGreater(self.window.preview.revision, revision)
            future.set_result(self.full_data)
            self.window.tick()
            self.assertFalse(self.window.preview.full_resolution)
            self.assertEqual(self.window.preview.result.size().toTuple(), (600, 900))
            self.assertEqual(self.window.preview.zoom, 1)

    def test_crop_then_cancel_invalidates_an_inflight_detail_request(self):
        future = Future()
        with patch.object(self.window.pool, "submit", return_value=future):
            self.wheel()
            self.window.tick()
            self.window.crop()
            self.assertTrue(self.window.preview.edit)
            self.window.exit_crop()
            future.set_result(self.full_data)
            self.window.tick()
            self.assertFalse(self.window.preview.full_resolution)
            self.assertEqual(self.window.preview.result.size().toTuple(), (600, 900))

    def test_rotated_page_cannot_receive_the_previous_pages_detail(self):
        future = Future()
        with patch.object(self.window.pool, "submit", return_value=future):
            self.wheel()
            self.window.tick()
        original = self.window.pages[0]
        rotated = replace(original, rotation=1)
        self.window.results[rotated.scan_key()] = self.low_data
        self.window.change([rotated, self.window.pages[1]])
        future.set_result(self.full_data)
        self.window.tick()
        self.assertEqual(self.window.preview.page.rotation, 1)
        self.assertFalse(self.window.preview.full_resolution)
        self.assertEqual(self.window.preview.result.size().toTuple(), (600, 900))

    def test_automatic_failure_is_quiet_and_manual_request_can_retry(self):
        failed, retried = Future(), Future()
        with patch.object(self.window.pool, "submit", side_effect=[failed, retried]) as submit, \
                patch("ui.window.QMessageBox.warning") as warning:
            self.wheel()
            self.window.tick()
            failed.set_exception(OSError("read failure"))
            self.window.tick()
            self.wheel(1)
            for _ in range(4):
                self.window.tick()
            submit.assert_called_once()
            warning.assert_not_called()
            self.assertIn("高清预览未载入", self.window.task.text())
            self.window.detail()
            self.assertEqual(submit.call_count, 2)
            retried.set_result(self.full_data)
            self.window.tick()
            preview = self.window.preview
            rect = preview.content_rect(preview.panel(), False)
            self.assertAlmostEqual(rect.width()*preview.devicePixelRatioF(), preview.result.width(), places=5)
            self.assertTrue(preview.full_resolution)

    def test_manual_one_to_one_reuses_pending_job_and_loaded_image(self):
        future = Future()
        action = next(a for a in self.window.edit_btn.menu().actions() if a.text() == "原始尺寸")
        with patch.object(self.window.pool, "submit", return_value=future) as submit:
            self.wheel()
            self.window.tick()
            action.trigger()
            submit.assert_called_once()
            self.assertEqual(self.window.pending[future][0], "detail")
            future.set_result(self.full_data)
            self.window.tick()
            preview = self.window.preview
            preview.view = VIEWS[2]
            preview.zoom = 3
            preview.pan = QPointF(13, 29)
            action.trigger()
            submit.assert_called_once()
            rect = preview.content_rect(preview.compare_panel(1), False)
            self.assertAlmostEqual(rect.width()*preview.devicePixelRatioF(), preview.result.width(), places=5)
            self.assertEqual(preview.pan, QPointF())

    def test_resolution_threshold_uses_actual_comparison_panel_and_hidpi(self):
        preview = Preview()
        preview.resize(1100, 1100)
        preview.set_page(self.window.pages[0], QImage(str(self.low)), QImage(str(self.low)))
        with patch.object(preview, "devicePixelRatioF", return_value=1.):
            self.assertTrue(preview.needs_detail())
            preview.view = VIEWS[2]
            self.assertFalse(preview.needs_detail())
        with patch.object(preview, "devicePixelRatioF", return_value=2.):
            self.assertTrue(preview.needs_detail())
        preview.full_resolution = True
        self.assertFalse(preview.needs_detail())
        preview.close()

    def test_original_sized_small_images_do_not_reload(self):
        preview = self.window.preview
        page = replace(self.window.active(), source=inspect(self.low)[0])
        preview.set_page(page, QImage(str(self.low)), QImage(str(self.low)))
        preview.zoom = 20
        self.assertFalse(preview.needs_detail())

    def test_paused_and_full_worker_pool_defer_automatic_detail(self):
        self.wheel()
        self.assertTrue(self.window.preview.needs_detail())
        # Pause applies to automatic work as it does to the other scan jobs.
        self.window.control.paused.set()
        with patch.object(self.window.pool, "submit") as submit:
            self.window.tick()
            submit.assert_not_called()
        self.window.control.paused.clear()
        blockers = [Future() for _ in range(self.window.pool_size)]
        for future in blockers:
            self.window.pending[future] = ("preview", self.window.pages[1])
        deferred = Future()
        with patch.object(self.window.pool, "submit", return_value=deferred) as submit:
            self.window.tick()
            submit.assert_not_called()
            self.window.pending.pop(blockers[0])
            self.window.tick()
            submit.assert_called_once()
            self.assertEqual(self.window.pending[deferred][0], "detail_auto")

    def test_real_detail_job_reads_original_pixels_without_model_inference(self):
        def run_job(fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

        with patch("core.jobs.analyze", side_effect=AssertionError("must reuse confirmed geometry")), \
                patch.object(self.window.pool, "submit", side_effect=run_job):
            self.wheel()
            self.window.tick()
            self.window.tick()
        preview = self.window.preview
        self.assertTrue(preview.full_resolution)
        self.assertEqual(preview.result.size().toTuple(), (1200, 1800))
        self.assertEqual(preview.result.pixelColor(731, 1201).getRgb(), (233, 240, 248, 255))


if __name__ == "__main__":
    unittest.main()
