from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue
import re

from PySide6.QtCore import Qt, QSize, QTimer
from PySide6.QtGui import QAction, QIcon, QImage, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog,
    QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QSplitter, QVBoxLayout, QWidget)

from core.export import destinations, export, fingerprint, guard, ExportError
from core.conversion import WORD, PDF, convert
from core.cache import SessionCache
from core.geometry import valid_quad
from core.jobs import Cancelled, Control, concurrency, import_job, preview_job
from core.model import Page
from core.sources import InputError, natural
from core.errors import describe_error
from .panels import ExportDialog, button, title
from .conversion import ConversionDialog
from .preview import Preview, VIEWS
from .page_list import PageList, PageDelegate


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LightScan 1.5.2")
        self.setAcceptDrops(True)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1140, int(screen.width()*.96)), min(780, int(screen.height()*.93)))
        self.setMinimumSize(740, 480)
        self.pages, self.undo_stack, self.redo_stack = [], [], []
        self.protected = set()
        self.counter = 0
        self.cache_dir = SessionCache()
        self.cache = Path(self.cache_dir.name)
        self.pool_size = concurrency()
        self.pool = ThreadPoolExecutor(max_workers=self.pool_size)
        self.pending, self.results, self.errors, self.geometry = {}, {}, {}, {}
        self.detail_views, self.detail_failures = {}, set()
        self.events = SimpleQueue()
        self.control = Control()
        self.stopped = self.closing = self.exporting = self.importing = False
        self.display_key = None
        self.ticking = False
        self.items = {}
        self.build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(90)
        self.refresh()

    def build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("toolbar")
        top = QHBoxLayout(bar)
        top.setContentsMargins(22, 13, 22, 13)
        top.setSpacing(10)
        mark = QLabel()
        mark.setPixmap(self.windowIcon().pixmap(32, 32))
        top.addWidget(mark)
        brand = QLabel("LightScan")
        brand.setObjectName("brand")
        top.addWidget(brand)
        top.addStretch()
        self.open_btn = button("导入文件", self.pick)
        top.addWidget(self.open_btn)
        self.more_btn = button("更多", style="menuButton")
        menu = QMenu(self.more_btn)
        self.folder_action = menu.addAction("导入文件夹…", self.pick_folder)
        menu.addSeparator()
        for direction in (WORD, PDF):
            menu.addAction(direction, lambda checked=False, d=direction: self.conversion_dialog(d))
        menu.addSeparator()
        self.undo_action = menu.addAction("撤销", self.undo)
        self.redo_action = menu.addAction("重做", self.redo)
        self.more_btn.setMenu(menu)
        top.addWidget(self.more_btn)
        self.export_btn = button("导出 PDF", self.export_dialog, "primary")
        top.addWidget(self.export_btn)
        layout.addWidget(bar)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        layout.addWidget(split, 1)
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setMinimumWidth(185)
        self.sidebar.setMaximumWidth(350)
        ll = QVBoxLayout(self.sidebar)
        ll.setContentsMargins(12, 16, 12, 10)
        head = QHBoxLayout()
        head.setContentsMargins(5, 0, 0, 2)
        self.list_title = title("页面")
        head.addWidget(self.list_title)
        head.addStretch()
        self.clear_btn = button("清空", self.clear_pages, "link")
        self.clear_btn.setToolTip("移除全部页面，可撤销")
        head.addWidget(self.clear_btn)
        ll.addLayout(head)
        self.list = PageList()
        self.list.setItemDelegate(PageDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.setSpacing(1)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.setDefaultDropAction(Qt.MoveAction)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.context)
        self.list.currentItemChanged.connect(self.selection_changed)
        self.list.itemSelectionChanged.connect(self.status)
        self.list.model().rowsMoved.connect(self.moved)
        self.list.external.connect(self.start_import)
        ll.addWidget(self.list)
        split.addWidget(self.sidebar)

        mid = QWidget()
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)
        self.preview_bar = QFrame()
        self.preview_bar.setObjectName("previewBar")
        mt = QHBoxLayout(self.preview_bar)
        mt.setContentsMargins(22, 10, 20, 10)
        self.preview_title = title("扫描预览")
        mt.addWidget(self.preview_title)
        mt.addStretch()
        self.segments = QFrame()
        self.segments.setObjectName("segments")
        segment_layout = QHBoxLayout(self.segments)
        segment_layout.setContentsMargins(3, 3, 3, 3)
        segment_layout.setSpacing(1)
        self.segment_buttons = []
        for i, label in [(1, "原图"), (0, "扫描件")]:
            segment = button(label, lambda checked=False, idx=i: self.set_view(idx), "segment")
            segment.setCheckable(True)
            segment.setChecked(i == 0)
            self.segment_buttons.append((i, segment))
            segment_layout.addWidget(segment)
        mt.addWidget(self.segments)
        self.edit_btn = button("编辑", style="menuButton")
        page_menu = QMenu(self.edit_btn)
        self.rotation_actions = []
        for label, turns, key in [("顺时针 90°", 1, "Ctrl+R"),
                                  ("逆时针 90°", -1, "Ctrl+Shift+R"),
                                  ("旋转 180°", 2, "Ctrl+Alt+R")]:
            action = QAction(label, self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda checked=False, amount=turns: self.rotate(turns=amount))
            self.addAction(action)
            page_menu.addAction(action)
            self.rotation_actions.append(action)
        page_menu.addSeparator()
        page_menu.addAction("调整裁剪四角", self.crop)
        page_menu.addSeparator()
        page_menu.addAction("适应窗口", lambda: self.preview.fit())
        page_menu.addAction("原始尺寸", self.detail)
        for i in (2, 3):
            page_menu.addAction(VIEWS[i], lambda checked=False, idx=i: self.set_view(idx))
        self.edit_btn.setMenu(page_menu)
        mt.addWidget(self.edit_btn)
        self.cancel_crop = button("取消", self.exit_crop)
        self.crop_btn = button("确认四角", self.crop, "primary")
        mt.addWidget(self.cancel_crop)
        mt.addWidget(self.crop_btn)
        self.cancel_crop.hide()
        self.crop_btn.hide()
        ml.addWidget(self.preview_bar)
        self.preview = Preview()
        self.preview.dropped.connect(self.start_import)
        self.preview.openFiles.connect(self.pick)
        ml.addWidget(self.preview, 1)
        split.addWidget(mid)
        split.setSizes([225, 900])
        split.setStretchFactor(1, 1)

        self.foot = QFrame()
        self.foot.setObjectName("footer")
        bottom = QHBoxLayout(self.foot)
        bottom.setContentsMargins(18, 5, 18, 5)
        self.count = QLabel()
        self.count.setObjectName("muted")
        self.task = QLabel("就绪")
        self.task.setObjectName("muted")
        self.progress = QProgressBar()
        self.progress.setFixedSize(84, 5)
        self.progress.setTextVisible(False)
        bottom.addWidget(self.task)
        bottom.addWidget(self.progress)
        bottom.addStretch()
        bottom.addWidget(self.count)
        self.pause_btn = button("暂停", self.pause_resume, "link")
        self.stop_btn = button("取消任务", self.stop, "flat")
        self.undo_btn = button("撤销清空", self.undo, "link")
        for btn in (self.pause_btn, self.stop_btn, self.undo_btn):
            bottom.addWidget(btn)
        layout.addWidget(self.foot)
        for key, fn in [("Ctrl+O", self.pick), ("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                        ("Delete", self.remove), ("Ctrl+E", self.export_dialog)]:
            a = QAction(self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
            self.addAction(a)

    def active(self):
        i = self.list.currentRow()
        return self.pages[i] if 0 <= i < len(self.pages) else None

    def selected(self):
        return {item.data(Qt.UserRole) for item in self.list.selectedItems()}

    def snapshot(self):
        self.undo_stack.append(tuple(self.pages))
        self.undo_stack = self.undo_stack[-64:]
        self.redo_stack.clear()

    def change(self, pages, focus=None):
        if self.exporting or pages == self.pages:
            return
        self.snapshot()
        self.pages = list(pages)
        self.refresh(focus)

    def undo(self):
        if self.undo_stack and not self.exporting and not self.importing:
            self.redo_stack.append(tuple(self.pages))
            self.pages = list(self.undo_stack.pop())
            self.task.setText("已撤销")
            self.refresh()

    def redo(self):
        if self.redo_stack and not self.exporting and not self.importing:
            self.undo_stack.append(tuple(self.pages))
            self.pages = list(self.redo_stack.pop())
            self.task.setText("已重做")
            self.refresh()

    def describe(self, i, page, item):
        key = page.scan_key()
        data = self.results.get(key)
        if key in self.errors:
            state = "处理失败"
        elif data:
            state = "保留矢量" if page.native else "待检查" if data.geom.review else "已处理"
            if not page.native and not data.geom.review:
                if data.geom.surface is not None:
                    state = "曲面已展平"
                elif data.geom.lighting is not None:
                    state = "已校正光照"
            if data.geom.model_notice:
                state = "兼容处理 · 待检查"
            item.setIcon(QIcon(str(data.thumb)))
        else:
            state = "已取消" if self.stopped else "待处理"
        item.setText(f"{page.source.name}\n第 {i+1} 页 · {state}")
        extra = self.errors.get(key, "")
        if data and not page.native:
            extra = "手动裁剪" if page.corners else f"边缘评分 {data.geom.confidence:.0%}"
            if data.geom.model_notice:
                extra = data.geom.model_notice
            elif data.geom.review:
                extra += " · 请核对纸边"
        item.setToolTip(f"{page.source.title}\n{state}　{extra}")
        item.setSizeHint(QSize(150, 68))

    def refresh(self, focus=None):
        old = self.list.currentItem()
        uid = focus or (old.data(Qt.UserRole) if old else None)
        selected = self.selected()
        self.list.blockSignals(True)
        self.list.clear()
        self.items = {}
        current = None
        for i, page in enumerate(self.pages):
            item = QListWidgetItem()
            item.setData(Qt.UserRole, page.uid)
            self.describe(i, page, item)
            self.list.addItem(item)
            self.items[page.uid] = item
            if page.uid == uid:
                current = item
        if self.pages:
            self.list.setCurrentItem(current or self.list.item(0))
            for key in selected:
                if key in self.items:
                    self.items[key].setSelected(True)
        self.list.blockSignals(False)
        self.selection_changed()
        self.status()

    def selection_changed(self, *_):
        self.display_key = None
        self.exit_crop()
        self.show_current()

    def show_current(self):
        p = self.active()
        if not p:
            if self.display_key == "empty":
                return
            self.display_key = "empty"
            self.preview.set_page(None)
            self.preview_title.setText("扫描预览")
            return
        data = self.results.get(p.scan_key())
        key = (p, bool(data), self.errors.get(p.scan_key()), self.stopped)
        if key == self.display_key:
            return
        self.display_key = key
        self.preview_title.setText(f"第 {self.list.currentRow()+1} 页")
        self.preview.set_page(p, QImage(str(data.raw)) if data else None, QImage(str(data.result)) if data else None,
                              self.errors.get(p.scan_key()) or ("已取消处理" if self.stopped else "正在准备预览…"))

    def set_view(self, index):
        self.exit_crop()
        for i, segment in self.segment_buttons:
            segment.setChecked(i == index)
        self.preview.view = VIEWS[index]
        self.preview.fit()

    def pick(self, *_ , insert=False):
        if self.importing or self.exporting:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "导入文档", "", "文档 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.pdf *.doc *.docx)")
        if paths:
            self.start_import(paths, self.active().uid if insert and self.active() else None)

    def pick_folder(self):
        if not self.importing and not self.exporting:
            path = QFileDialog.getExistingDirectory(self, "导入文件夹")
            if path:
                self.start_import([path])

    def start_import(self, paths, anchor=None):
        if self.importing or self.exporting or self.closing or not paths:
            return
        if len(paths) == 1 and Path(paths[0]).suffix.lower() in {".doc", ".docx"}:
            self.conversion_dialog(WORD, paths[0])
            return
        if self.stopped:
            self.reset_control()
        self.importing = True
        self.task.setText("正在读取文件")
        future = self.pool.submit(import_job, paths, self.control, self.cache)
        self.pending[future] = ("import", anchor)
        self.status()

    def reset_control(self):
        self.control.paused.clear()
        self.stopped = False
        self.control = Control()
        self.task.setText("就绪")
        self.pause_btn.setText("暂停")

    def pause_resume(self):
        if self.stopped:
            self.reset_control()
            self.refresh()
        elif self.control.paused.is_set():
            self.control.paused.clear()
            self.pause_btn.setText("暂停")
            self.task.setText("正在继续")
        else:
            self.control.paused.set()
            self.pause_btn.setText("继续")
            self.task.setText("已暂停 · 当前步骤完成后生效")

    def stop(self):
        self.control.cancel.set()
        self.control.paused.clear()
        self.stopped = True
        self.pause_btn.setText("继续处理")
        self.task.setText("已取消 · 已完成页面保留")
        self.refresh()

    def sort_pages(self, index):
        keys = [lambda p: (natural(p.source.name), p.source.index), lambda p: p.order,
                lambda p: (p.source.taken, natural(p.source.name), p.source.index)]
        self.change(sorted(self.pages, key=keys[index]))

    def moved(self, *_):
        order = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        mapping = {p.uid: p for p in self.pages}
        if set(order) == set(mapping):
            self.snapshot()
            self.pages = [mapping[k] for k in order]
            QTimer.singleShot(0, self.refresh)

    def context(self, pos):
        if self.exporting:
            return
        menu = QMenu(self)
        sort_menu = menu.addMenu("排序")
        for i, name in enumerate(("自然文件名", "导入顺序", "拍摄时间")):
            sort_menu.addAction(name, lambda checked=False, idx=i: self.sort_pages(idx))
        menu.addAction("全选页面", self.list.selectAll)
        menu.addAction("取消选择", self.list.clearSelection)
        menu.addSeparator()
        menu.addAction("在此页前插入…", lambda: self.pick(insert=True))
        for action in self.rotation_actions:
            menu.addAction(action)
        for label, fn in [("调整裁剪四角", self.crop), ("重新处理", self.retry), ("移除所选页面", self.remove)]:
            menu.addAction(label, fn)
        p = self.active()
        if p:
            if p.corners is not None:
                menu.addAction("恢复原生 PDF" if p.source.kind == "native" else "恢复自动裁剪",
                               lambda: self.set_corners(p, None))
            if p.native:
                menu.addAction("转为扫描图像", lambda: self.set_corners(p, ((0, 0), (1, 0), (1, 1), (0, 1))))
        menu.addSeparator()
        menu.addAction("清空列表", self.clear_pages)
        menu.exec(self.list.mapToGlobal(pos))

    def set_corners(self, page, corners):
        self.change([replace(p, corners=corners) if p.uid == page.uid else p for p in self.pages])

    def rotate(self, *, turns=1):
        if self.exporting or self.importing or self.preview.edit:
            return
        ids = self.selected()
        # Rotation is metadata: every preview/export starts from the source and
        # shares the same geometry, so repeated turns do not resample old scans.
        self.change([replace(p, rotation=(p.rotation+turns)%4) if p.uid in ids else p for p in self.pages])

    def remove(self):
        ids = self.selected()
        self.change([p for p in self.pages if p.uid not in ids])

    def clear_pages(self):
        if self.pages and not self.exporting and not self.importing:
            self.change([])
            self.task.setText("列表已清空 · 可撤销")

    def conversion_dialog(self, direction, initial=None):
        if self.importing or self.exporting or self.closing:
            return
        p = self.active()
        if initial is None and direction == PDF and p and p.source.path.suffix.lower() == ".pdf":
            initial = p.source.path
        dlg = ConversionDialog(self, direction, initial)
        while dlg.exec() == QDialog.Accepted:
            src = Path(dlg.source.text()).resolve()
            dst = Path(dlg.dest.text()).resolve()
            try:
                guard([dst], [src, *self.protected])
                expected = fingerprint(dst)
            except (OSError, ExportError) as exc:
                QMessageBox.warning(self, "无法保存", str(exc))
                continue
            if expected and QMessageBox.question(self, "文件重名", f"已有 {dst.name}，确认替换？") != QMessageBox.Yes:
                continue
            if self.stopped or self.control.paused.is_set():
                self.reset_control()
            self.protected.add(src)
            self.exporting = True
            self.task.setText("正在启动本地转换")
            self.progress.setRange(0, 0)
            future = self.pool.submit(convert, src, dst, dlg.mode.currentText(), expected, set(self.protected),
                                      self.control.check, lambda i,n,msg: self.events.put((i,n,msg)))
            self.pending[future] = ("convert", None)
            self.status()
            return

    def retry(self):
        if self.stopped:
            self.reset_control()
        for page in self.pages:
            if page.uid in self.selected():
                self.results.pop(page.scan_key(), None)
                self.errors.pop(page.scan_key(), None)
                self.geometry.pop((page.uid, page.corners), None)
                self.detail_failures.discard(page)
        self.refresh()

    def crop(self):
        p = self.active()
        if not p or self.exporting or not (data := self.results.get(p.scan_key())):
            return
        if self.preview.edit:
            q = tuple(self.preview.quad)
            if not valid_quad(q):
                QMessageBox.information(self, "检查四角", "请让四个角围成凸四边形，并避免边线交叉。")
                return
            self.exit_crop()
            self.change([replace(page, corners=q) if page.uid == p.uid else page for page in self.pages])
        else:
            if p.native and QMessageBox.question(self, "裁剪原生 PDF", "手动裁剪将把此页转换为扫描图像。继续吗？") != QMessageBox.Yes:
                return
            self.preview.edit = True
            self.preview.revision += 1
            frame = ((0, 0), (1, 0), (1, 1), (0, 1))
            initial = p.corners or data.geom.corners or frame
            self.preview.quad = list(initial if valid_quad(initial) else frame)
            self.preview.fit()
            self.segments.hide()
            self.edit_btn.hide()
            self.crop_btn.show()
            self.cancel_crop.show()
        self.status()

    def exit_crop(self):
        self.preview.edit = False
        self.segments.show()
        self.edit_btn.show()
        self.crop_btn.hide()
        self.cancel_crop.hide()
        self.preview.update()
        self.status()

    def detail(self, *, automatic=False):
        p = self.active()
        if (not p or self.exporting or self.importing or self.stopped or self.closing
                or self.control.paused.is_set() or self.preview.edit
                or not (data := self.results.get(p.scan_key()))):
            return
        if self.preview.page == p and self.preview.full_resolution:
            if not automatic:
                self.preview.one_to_one()
            return
        if automatic and (p in self.detail_failures or len(self.pending) >= self.pool_size):
            return
        for future, (kind, page) in self.pending.items():
            if kind in ("detail", "detail_auto"):
                # A manual 1:1 request can reuse a matching automatic job.
                if not automatic and page == p:
                    self.pending[future] = ("detail", p)
                    self.detail_views[future] = self.preview.revision
                return
        self.detail_failures.discard(p)
        self.task.setText("正在载入全分辨率细节")
        f = self.pool.submit(preview_job, p, self.cache, self.control, data.geom, True)
        self.pending[f] = ("detail_auto" if automatic else "detail", p)
        self.detail_views[f] = self.preview.revision

    def export_dialog(self):
        if not self.pages or self.exporting or self.importing:
            return
        pages = list(self.pages)
        failed = [p for p in pages if p.scan_key() in self.errors]
        if failed:
            box = QMessageBox(QMessageBox.Warning, "预览未完成",
                              f"{len(failed)} 页预览失败。可以重新读取源文件并尝试导出。", parent=self)
            box.setDetailedText("\n".join(f"{p.source.title}　{self.errors[p.scan_key()]}" for p in failed))
            retry = box.addButton("重新处理并导出全部", QMessageBox.AcceptRole)
            skip = (box.addButton("仅导出其余页面", QMessageBox.ActionRole)
                    if len(failed) < len(pages) else None)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(retry)
            box.exec()
            if skip is not None and box.clickedButton() == skip:
                pages = [p for p in pages if p.scan_key() not in self.errors]
            elif box.clickedButton() != retry:
                return
        dlg = ExportDialog(self, pages, self.results)
        while dlg.exec() == QDialog.Accepted:
            name = dlg.name.text().strip()
            folder = Path(dlg.folder.text())
            if (not name or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((".", " "))
                    or Path(name).is_reserved() or not folder.is_dir()):
                QMessageBox.information(self, "保存位置无效", "请输入有效的 Windows 文件名并选择现有文件夹。")
                continue
            base = folder/name
            kind = dlg.kind.currentText()
            paths = destinations(base, len(pages), kind)
            try:
                guard(paths, self.protected)
                expected = {p: fingerprint(p) for p in paths}
            except (OSError, ExportError) as exc:
                QMessageBox.warning(self, "无法保存", str(exc))
                continue
            existing = [p for p, sig in expected.items() if sig]
            if existing and QMessageBox.question(self, "文件重名", f"已有 {len(existing)} 个同名文件（{existing[0].name}）。确认替换？") != QMessageBox.Yes:
                continue
            if self.stopped or self.control.paused.is_set():
                self.reset_control()
            self.exporting = True
            pages = dlg.output_pages()
            geoms = {p.uid: self.results[p.scan_key()].geom for p in pages if p.scan_key() in self.results}
            future = self.pool.submit(export, tuple(pages), base, kind, expected, set(self.protected), geoms,
                                      None, dlg.target.value(), self.control.check,
                                      lambda i, n, msg: self.events.put((i, n, msg)))
            self.pending[future] = ("export", None)
            self.task.setText("正在准备导出")
            self.status()
            return

    def tick(self):
        if self.ticking:
            return
        self.ticking = True
        try:
            self.poll_jobs()
        finally:
            self.ticking = False

    def poll_jobs(self):
        while not self.events.empty():
            i, n, msg = self.events.get()
            self.progress.setRange(0, n)
            self.progress.setValue(i)
            if not self.control.paused.is_set() and not self.stopped:
                self.task.setText(f"{msg}　{i}/{n}")
        for future in list(self.pending):
            if not future.done():
                continue
            kind, value = self.pending.pop(future)
            detail_revision = self.detail_views.pop(future, None)
            if kind == "import":
                self.importing = False
            if kind in ("export", "convert"):
                self.exporting = False
            if self.closing:
                continue
            try:
                result = future.result()
                if kind == "import":
                    sources, issues, inputs = result
                    self.protected.update(inputs)
                    if sources:
                        new = [Page(s, self.counter+i) for i, s in enumerate(sources)]
                        self.counter += len(new)
                        idx = next((i for i, p in enumerate(self.pages) if p.uid == value), len(self.pages))
                        self.set_view(0)
                        self.change(self.pages[:idx]+new+self.pages[idx:], new[0].uid)
                    self.task.setText("正在处理" if sources else "未找到支持的文档")
                    if issues:
                        box = QMessageBox(QMessageBox.Warning, "部分文件无法导入", f"{len(issues)} 个文件无法导入。其余页面已加入列表。", parent=self)
                        box.setDetailedText("\n".join(issues))
                        box.exec()
                elif kind == "preview":
                    self.results[value.scan_key()] = result
                    self.geometry[(value.uid, value.corners)] = result.geom
                    self.update_item(value)
                elif kind in ("detail", "detail_auto"):
                    if (self.active() == value and self.preview.page == value and not self.preview.edit
                            and self.preview.revision == detail_revision):
                        raw, scan = QImage(str(result.raw)), QImage(str(result.result))
                        if raw.isNull() or scan.isNull():
                            raise ValueError("全分辨率预览无法读取")
                        self.preview.set_page(value, raw, scan, reset=False, full_resolution=True)
                        if kind == "detail":
                            self.preview.one_to_one()
                    if self.task.text() == "正在载入全分辨率细节":
                        self.task.setText("就绪")
                elif kind == "export":
                    self.task.setText("导出完成")
                    QMessageBox.information(self, "导出完成", f"已保存 {len(result)} 个文件。\n{result[0]}")
                elif kind == "convert":
                    path, scans = result
                    self.task.setText("转换完成")
                    note = f"\n{scans} 个扫描或图形页的识别结果已附在文末，请核对。" if scans else ""
                    QMessageBox.information(self, "转换完成", f"已保存到\n{path}{note}")
            except Cancelled:
                pass
            except Exception as exc:
                msg = describe_error(exc, {"preview": "预览", "export": "导出", "detail": "载入原图", "detail_auto": "载入原图",
                                           "import": "导入", "convert": "文档转换"}.get(kind, "处理"))
                if kind == "preview":
                    self.errors[value.scan_key()] = msg
                    self.update_item(value)
                elif kind == "detail_auto":
                    self.detail_failures.add(value)
                    if self.active() == value:
                        self.task.setText("高清预览未载入 · 可在编辑中重试原始尺寸")
                else:
                    if kind == "detail":
                        self.detail_failures.add(value)
                    self.task.setText("任务失败")
                    QMessageBox.warning(self, "任务失败", msg)
        if self.closing:
            if not self.pending:
                self.close()
            return
        if not self.stopped and not self.exporting and not self.control.paused.is_set():
            self.show_current()
            if self.preview.needs_detail():
                self.detail(automatic=True)
            pending_keys = {v.scan_key() for k, v in self.pending.values() if k == "preview"}
            pending_geometry = {(v.uid, v.corners) for k, v in self.pending.values() if k == "preview"}
            current = self.active()
            for page in ([current] if current else [])+self.pages:
                if len(self.pending) >= self.pool_size:
                    break
                key = page.scan_key()
                if key in self.results or key in self.errors or key in pending_keys:
                    continue
                geometry_key = (page.uid, page.corners)
                # A turn made during the first preview must wait for its
                # geometry, rather than starting the model again in parallel.
                if geometry_key not in self.geometry and geometry_key in pending_geometry:
                    continue
                f = self.pool.submit(preview_job, page, self.cache, self.control, self.geometry.get(geometry_key))
                self.pending[f] = ("preview", page)
                pending_keys.add(key)
                pending_geometry.add(geometry_key)
                if not self.importing:
                    self.task.setText("正在处理")
        self.show_current()
        self.status()

    def update_item(self, page):
        item = self.items.get(page.uid)
        if item:
            i = self.list.row(item)
            self.describe(i, self.pages[i], item)

    def status(self):
        total = len(self.pages)
        done = sum(p.scan_key() in self.results for p in self.pages)
        failed = sum(p.scan_key() in self.errors for p in self.pages)
        review = sum(bool(d and d.geom.review) for p in self.pages if (d := self.results.get(p.scan_key())))
        self.sidebar.setVisible(bool(total))
        self.preview_bar.setVisible(bool(total))
        self.list_title.setText(f"页面 · {total}")
        self.count.setText(f"已处理 {done}/{total}" + (f"　待检查 {review}" if review else "") + (f"　失败 {failed}" if failed else ""))
        self.count.setVisible(bool(total))
        if not self.exporting:
            self.progress.setRange(0, max(total, 1))
            self.progress.setValue(done+failed)
            if total and done+failed == total and self.task.text() in ("正在处理", "正在继续"):
                self.task.setText("处理完成")
        busy = self.exporting or self.importing
        self.more_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(bool(total) and not busy)
        self.open_btn.setEnabled(not busy)
        self.export_btn.setEnabled(bool(total) and not busy)
        self.list.setDragEnabled(not self.exporting)
        self.undo_action.setEnabled(bool(self.undo_stack) and not busy)
        self.redo_action.setEnabled(bool(self.redo_stack) and not busy)
        self.undo_btn.setVisible(not total and bool(self.undo_stack) and not busy)
        for obj in (self.edit_btn, self.crop_btn, self.segments):
            obj.setEnabled(bool(total) and not busy)
        for action in self.rotation_actions:
            action.setEnabled(bool(self.selected()) and not busy and not self.preview.edit)
        working = bool(self.pending) or done+failed < total
        converting = any(kind == "convert" for kind, _ in self.pending.values())
        self.pause_btn.setVisible((working or self.stopped or self.control.paused.is_set()) and not converting)
        self.stop_btn.setVisible(working and not self.stopped)
        self.progress.setVisible(working and not self.stopped)
        self.foot.setVisible(bool(total or self.undo_stack or working or self.task.text() != "就绪"))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.start_import([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
        e.acceptProposedAction()

    def closeEvent(self, e):
        self.closing = True
        self.control.cancel.set()
        self.control.paused.clear()
        if self.pending:
            self.task.setText("正在结束后台任务")
            e.ignore()
            return
        self.timer.stop()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.cache_dir.cleanup()
        e.accept()

