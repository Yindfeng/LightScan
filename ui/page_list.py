from PySide6.QtCore import QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QListWidget, QStyle, QStyledItemDelegate


class PageList(QListWidget):
    external = Signal(list)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            self.external.emit([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
            e.acceptProposedAction()
        else:
            super().dropEvent(e)


class PageDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = QRectF(option.rect).adjusted(0, 1, 0, -1)
        if option.state & QStyle.State_Selected:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#e5efff"))
            painter.drawRoundedRect(rect, 9, 9)
        elif option.state & QStyle.State_MouseOver:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#f0f1f4"))
            painter.drawRoundedRect(rect, 9, 9)
        frame = QRectF(rect.left()+10, rect.top()+9, 40, rect.height()-18)
        painter.setPen(QPen(QColor("#dce0e6"), .8))
        painter.setBrush(Qt.white)
        painter.drawRoundedRect(frame, 3, 3)
        icon = index.data(Qt.DecorationRole)
        if icon and not icon.isNull():
            box = frame.adjusted(2, 2, -2, -2).toRect()
            icon.paint(painter, box, Qt.AlignCenter)
        x = round(frame.right()+11)
        room = max(1, round(rect.right()-x-8))
        lines = (index.data(Qt.DisplayRole) or "").split("\n", 1)
        font = QFont(option.font)
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor("#181b20"))
        painter.drawText(QRect(x, round(rect.center().y())-19, room, 22),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         painter.fontMetrics().elidedText(lines[0], Qt.ElideMiddle, room))
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        status = lines[1] if len(lines)>1 else ""
        warn = "检查" in status or "失败" in status
        painter.setPen(QColor("#9b5605" if warn else "#53627a"))
        painter.drawText(QRect(x, round(rect.center().y())+3, room, 18), Qt.AlignLeft | Qt.AlignVCenter,
                         painter.fontMetrics().elidedText(status, Qt.ElideRight, room))
        painter.restore()

