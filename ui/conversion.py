from pathlib import Path

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QVBoxLayout)
from core.conversion import EDITABLE, FACSIMILE, PDF
from .panels import button, combo


class ConversionDialog(QDialog):
    def __init__(self, parent, direction, initial=None):
        super().__init__(parent)
        self.to_word = direction == PDF
        self.setWindowTitle(direction)
        self.setMinimumWidth(565)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 16)
        form = QFormLayout()
        self.source = QLineEdit()
        self.dest = QLineEdit()
        self.source.setReadOnly(True)
        self.dest.setReadOnly(True)
        for label, field, action in (("源文件", self.source, self.pick_source), ("保存为", self.dest, self.pick_dest)):
            row = QHBoxLayout()
            row.addWidget(field)
            row.addWidget(button("选择…", action))
            form.addRow(label, row)
        self.mode = combo((EDITABLE, FACSIMILE))
        if self.to_word:
            form.addRow("转换方式", self.mode)
        layout.addLayout(form)
        note = QLabel("文字 PDF 将重建段落和表格。扫描页保留原页图像，识别文字附在文末，供核对和编辑。"
                      if self.to_word else "使用本机 Microsoft Word 或 LibreOffice Writer 按原版式生成 PDF。")
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        self.mode.currentIndexChanged.connect(lambda i: note.setText(
            "每张扫描件完整放入一页 Word，保留横竖方向。超大页面自动等比缩小。" if i else
            "文字 PDF 将重建段落和表格。扫描页保留原页图像，识别文字附在文末，供核对和编辑。"))
        actions = QDialogButtonBox()
        actions.addButton("取消", QDialogButtonBox.RejectRole)
        self.go = actions.addButton("开始转换", QDialogButtonBox.AcceptRole)
        self.go.setObjectName("primary")
        self.go.setEnabled(False)
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        if initial:
            self.set_source(initial)

    def set_source(self, path):
        path = Path(path).resolve()
        self.source.setText(str(path))
        self.dest.setText(str(path.with_suffix(".docx" if self.to_word else ".pdf")))
        self.go.setEnabled(True)

    def pick_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择源文件", self.source.text(),
                                              "PDF (*.pdf)" if self.to_word else "Word (*.docx *.doc)")
        if path:
            self.set_source(path)

    def pick_dest(self):
        ext = ".docx" if self.to_word else ".pdf"
        path, _ = QFileDialog.getSaveFileName(self, "保存位置", self.dest.text(), f"文档 (*{ext})",
                                               options=QFileDialog.DontConfirmOverwrite)
        if path:
            self.dest.setText(path if path.lower().endswith(ext) else path+ext)

