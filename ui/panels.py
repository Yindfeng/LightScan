from collections import Counter
from dataclasses import replace
from pathlib import Path
from PySide6.QtCore import QStandardPaths

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QFormLayout, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit, QDialog, QDialogButtonBox, QFileDialog, QGridLayout)

from core.export import KINDS, PRESETS
from core.model import PAPERS, placement


def combo(items):
    obj = QComboBox()
    obj.addItems(list(items))
    return obj


def button(text, fn=None, style=None):
    obj = QPushButton(text)
    obj.setCursor(Qt.PointingHandCursor)
    obj.setAutoDefault(False)
    if fn:
        obj.clicked.connect(fn)
    if style:
        obj.setObjectName(style)
    return obj


def title(text):
    obj = QLabel(text)
    obj.setObjectName("section")
    return obj


def decimal(value, low, high, suffix):
    obj = QDoubleSpinBox()
    obj.setRange(low, high)
    obj.setDecimals(1)
    obj.setSuffix(suffix)
    obj.setValue(value)
    return obj


class ExportDialog(QDialog):
    def __init__(self, parent, pages, previews):
        super().__init__(parent)
        self.setWindowTitle("导出文档")
        self.setMinimumWidth(492)
        self.pages, self.previews = pages, previews
        self.source_counts = Counter(p.source.path for p in pages)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)
        root.addWidget(title(f"导出 {len(pages)} 页"))
        form = QFormLayout()
        form.setSpacing(10)
        self.kind = combo(KINDS)
        self.name = QLineEdit("LightScan 文档")
        self.folder = QLineEdit(QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or str(Path.home()))
        if not Path(self.folder.text()).is_dir():
            self.folder.setText(str(Path.home()))
        row = QHBoxLayout()
        row.addWidget(self.folder)
        row.addWidget(button("选择…", self.browse))
        form.addRow("文件名", self.name)
        form.addRow("位置", row)
        form.addRow("格式", self.kind)
        root.addLayout(form)

        self.expand = button("导出选项　⌄", style="flat")
        self.expand.setCheckable(True)
        root.addWidget(self.expand, 0, Qt.AlignLeft)
        self.details = QWidget()
        grid = QGridLayout(self.details)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(7)
        self.paper = combo([*PAPERS, "原始尺寸", "自定义"])
        self.direction = combo(["自动", "纵向", "横向"])
        self.w = decimal(210, 25, 1000, " mm")
        self.h = decimal(297, 25, 1000, " mm")
        self.margin = decimal(0, 0, 50, " mm")
        self.preset = combo(["自定义", *PRESETS])
        self.dpi = combo(["150", "200", "300", "600"])
        self.dpi.setCurrentText("300")
        self.quality = QSpinBox()
        self.quality.setRange(65, 98)
        self.quality.setValue(94)
        self.target = decimal(0, 0, 5000, " MB")
        self.target.setSpecialValueText("不限")
        for row, fields in enumerate([
            (("纸张", self.paper), ("方向", self.direction)),
            (("宽度", self.w), ("高度", self.h)),
            (("页边距", self.margin), ("预设", self.preset)),
            (("DPI", self.dpi), ("JPEG 品质", self.quality)),
            (("文件上限", self.target),)
        ]):
            for i, (name, widget) in enumerate(fields):
                label = QLabel(name)
                grid.addWidget(label, row, 2*i)
                grid.addWidget(widget, row, 2*i+1)
        self.custom_widgets = [grid.itemAtPosition(1,i).widget() for i in range(4)]
        root.addWidget(self.details)
        self.details.hide()
        self.expand.toggled.connect(self.expand_options)
        self.estimate = QLabel()
        self.estimate.setObjectName("muted")
        self.estimate.setWordWrap(True)
        root.addWidget(self.estimate)
        actions = QDialogButtonBox()
        actions.addButton("取消", QDialogButtonBox.RejectRole)
        go = actions.addButton("开始导出", QDialogButtonBox.AcceptRole)
        go.setDefault(True)
        go.setObjectName("primary")
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        root.addWidget(actions)
        self.paper.currentTextChanged.connect(self.paper_changed)
        self.preset.currentTextChanged.connect(self.preset_changed)
        for field in (self.kind, self.dpi, self.direction):
            field.currentTextChanged.connect(self.update_estimate)
        for field in (self.margin, self.quality, self.w, self.h, self.target):
            field.valueChanged.connect(self.update_estimate)
        self.paper_changed(self.paper.currentText())

    def expand_options(self, opened):
        self.details.setVisible(opened)
        self.expand.setText("收起选项　⌃" if opened else "导出选项　⌄")
        self.adjustSize()

    def paper_changed(self, name):
        for widget in self.custom_widgets:
            widget.setVisible(name == "自定义")
        self.update_estimate()

    def preset_changed(self, name):
        if name in PRESETS:
            dpi, quality = PRESETS[name]
            self.dpi.setCurrentText(str(dpi))
            self.quality.setValue(quality)
        self.dpi.setEnabled(name not in PRESETS)
        self.quality.setEnabled(name not in PRESETS)
        self.update_estimate()

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "选择保存位置", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def output_pages(self):
        return [replace(p, settings=replace(p.settings, paper=self.paper.currentText(),
                        direction=self.direction.currentText(), margin=self.margin.value(),
                        dpi=int(self.dpi.currentText()), quality=self.quality.value(),
                        custom=(self.w.value(), self.h.value()))) for p in self.pages]

    def update_estimate(self, *_):
        kind = self.kind.currentText()
        self.target.setEnabled(kind == KINDS[0])
        total = 0.
        for page in self.output_pages():
            data = self.previews.get(page.scan_key())
            if page.native and kind in KINDS[:2]:
                total += page.source.stamp[0]/self.source_counts[page.source.path]
            elif data:
                aspect = data.pixels[0]/data.pixels[1]
                _, (_, _, w, h) = placement(page, aspect)
                ratio = (w*h*(page.settings.dpi/25.4)**2)/(data.pixels[0]*data.pixels[1])
                if page.source.kind == "image" and kind in KINDS[:2]:
                    ratio = min(ratio, max(page.source.size)**2/max(data.pixels)**2)
                total += data.result.stat().st_size*ratio**.72*(page.settings.quality/94)**2*(2.6 if kind == KINDS[3] else 1)
            else:
                total += page.source.stamp[0]*.45
        self.estimate.setText(f"预计 {max(.01,total/1e6):.2f} MB，实际大小以导出文件为准。")

