from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QFont
from PySide6.QtWidgets import QWidget

from core.model import placement

VIEWS = ("处理结果", "原始图像", "左右对比", "滑动对比")


class Preview(QWidget):
    changed = Signal()
    dropped = Signal(list)
    openFiles = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setMinimumSize(180, 180)
        self.setMouseTracking(True)
        self.page = None
        self.raw, self.result = QImage(), QImage()
        self.view = VIEWS[0]
        self.zoom = 1.
        self.pan = QPointF()
        self.anchor = None
        self.split = .5
        self.drag = None
        self.edit = False
        self.quad = []
        self.message = ""
        self.hover_drop = False
        self.full_resolution = False
        self.revision = 0

    def fit(self):
        self.zoom, self.pan = 1., QPointF()
        self.update()

    def one_to_one(self):
        if self.result.isNull():
            return
        self.fit()
        raw = self.view == VIEWS[1] or self.edit
        panel = self.compare_panel(1) if self.view == VIEWS[2] and not self.edit else self.panel()
        rect = self.content_rect(panel, raw)
        width = self.raw.width() if raw else self.result.width()
        self.zoom = width/max(1, rect.width())/self.devicePixelRatioF()
        self.update()

    def set_page(self, page, raw=None, result=None, message="", reset=True, *, full_resolution=False):
        self.page, self.message = page, message
        self.raw, self.result = raw or QImage(), result or QImage()
        self.full_resolution = full_resolution
        if reset:
            self.revision += 1
            self.edit = False
            self.fit()
        self.update()

    def panel(self):
        return QRectF(self.rect()).adjusted(22, 22, -22, -22)

    def compare_panel(self, index):
        return QRectF(index*self.width()/2+9, 30, self.width()/2-18, self.height()-48)

    def needs_detail(self):
        """Request original pixels only when a visible image outgrows its preview."""
        if self.page is None or self.edit or self.full_resolution or self.raw.isNull() or self.result.isNull():
            return False
        if (self.page.source.kind == "image"
                and max(self.raw.width(), self.raw.height()) >= max(self.page.source.size)):
            return False
        if self.view == VIEWS[2]:
            panels = ((self.compare_panel(0), True), (self.compare_panel(1), False))
        elif self.view == VIEWS[3]:
            panels = ((self.panel(), True), (self.panel(), False))
        else:
            panels = ((self.panel(), self.view == VIEWS[1]),)
        ratio = self.devicePixelRatioF()
        for panel, raw in panels:
            image = self.raw if raw else self.result
            rect = self.content_rect(panel, raw)
            if rect.width()*ratio > image.width() or rect.height()*ratio > image.height():
                return True
        return False

    def sheet_rect(self, panel, original):
        im = self.raw if original else self.result
        if im.isNull():
            return QRectF()
        aspect = im.width()/im.height()
        if not original:
            (w, h), _ = placement(self.page, aspect)
            aspect = w/h
        width = min(panel.width(), panel.height()*aspect)*self.zoom
        height = width/aspect
        ctr = panel.center()+self.pan
        return QRectF(ctr.x()-width/2, ctr.y()-height/2, width, height)

    def content_rect(self, panel, original):
        sheet = self.sheet_rect(panel, original)
        if original or self.result.isNull():
            return sheet
        (w, h), (x, y, iw, ih) = placement(self.page, self.result.width()/self.result.height())
        return QRectF(sheet.x()+x*sheet.width()/w, sheet.y()+y*sheet.height()/h,
                      iw*sheet.width()/w, ih*sheet.height()/h)

    def draw_page(self, painter, panel, raw):
        rect = self.sheet_rect(panel, raw)
        painter.fillRect(rect.translated(1, 3), QColor("#d6d9df"))
        painter.fillRect(rect, Qt.white)
        painter.drawImage(self.content_rect(panel, raw), self.raw if raw else self.result)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#e9f2ff") if self.hover_drop else QColor("#f1f2f5"))
        area = self.panel()
        if self.page is None or self.raw.isNull():
            if self.page is not None:
                p.setPen(QColor("#636b77"))
                p.drawText(area, Qt.AlignCenter | Qt.TextWordWrap, self.message or "正在准备预览…")
                return
            self.draw_drop_target(p, area)
            return
        if self.edit or self.view in VIEWS[:2]:
            self.draw_page(p, area, self.edit or self.view == VIEWS[1])
        elif self.view == VIEWS[2]:
            for i, label in enumerate(("原图", "结果")):
                half = self.compare_panel(i)
                p.save()
                p.setClipRect(half)
                self.draw_page(p, half, i == 0)
                p.restore()
                p.setPen(QColor("#505866"))
                p.drawText(QRectF(half.x(), 4, half.width(), 22), Qt.AlignCenter, label)
        else:
            self.draw_page(p, area, False)
            x = self.width()*self.split
            p.save()
            p.setClipRect(QRectF(0, 0, x, self.height()))
            p.fillRect(self.rect(), QColor("#f1f2f5"))
            self.draw_page(p, area, True)
            p.restore()
            p.setPen(QPen(QColor("#0876ee"), 3))
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
            p.setBrush(QColor("#0876ee"))
            p.drawEllipse(QPointF(x, self.height()/2), 10, 10)
        if self.edit:
            points = self.handles()
            p.setPen(QPen(QColor("#0876ee"), 2))
            p.setBrush(QColor(8, 118, 238, 25))
            p.drawPolygon(QPolygonF(points))
            p.setBrush(Qt.white)
            for point in points:
                p.drawEllipse(point, 7, 7)

    def drop_box(self, area):
        width = min(570., area.width() - 12)
        height = min(284., area.height() - 12)
        center = area.center()
        return QRectF(center.x()-width/2, center.y()-height/2, width, height)

    def draw_drop_target(self, p, area):
        box = self.drop_box(area)
        pen = QPen(QColor("#3985ea" if self.hover_drop else "#c9cfd9"), 1.3)
        pen.setDashPattern([4., 4.])
        p.setPen(pen)
        p.setBrush(QColor("#f7fbff" if self.hover_drop else "#ffffff"))
        p.drawRoundedRect(box, 19, 19)
        c = box.center()
        x, y = c.x(), c.y()-46
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#eaf3ff"))
        p.drawRoundedRect(QRectF(x-30, y-30, 60, 60), 16, 16)
        pen = QPen(QColor("#0875ea"), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for dx, dy in ((-1,-1), (1,-1), (-1,1), (1,1)):
            corner = QPointF(x+dx*16, y+dy*16)
            p.drawLine(corner, corner-QPointF(dx*6, 0))
            p.drawLine(corner, corner-QPointF(0, dy*6))
        p.drawRoundedRect(QRectF(x-8.5, y-11, 17, 22), 2, 2)
        for length, offset in ((9,-3), (6,2)):
            p.drawLine(QPointF(x-4.5, y+offset), QPointF(x-4.5+length, y+offset))
        p.setPen(QColor("#1b2028"))
        font = QFont(self.font())
        font.setPixelSize(23)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        p.drawText(QRectF(box.x()+10, c.y()+1, box.width()-20, 37), Qt.AlignCenter, "导入文档")
        font.setPixelSize(14)
        font.setWeight(QFont.Weight.Normal)
        p.setFont(font)
        p.setPen(QColor("#666e7c"))
        p.drawText(QRectF(box.x()+16, c.y()+47, box.width()-32, 55),
                   Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                   "将照片或 PDF 拖入此处，自动生成清晰、统一的扫描文档。")

    def handles(self):
        r = self.content_rect(self.panel(), True)
        return [QPointF(r.x()+x*r.width(), r.y()+y*r.height()) for x, y in self.quad]

    def wheelEvent(self, event):
        if self.raw.isNull():
            return
        old = self.zoom
        self.zoom = min(20., max(.25, self.zoom * 1.18**(event.angleDelta().y()/120)))
        offset = event.position()-self.panel().center()
        self.pan = offset-(offset-self.pan)*(self.zoom/old)
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        if self.page is None:
            if self.drop_box(self.panel()).contains(event.position()):
                self.openFiles.emit()
            return
        pos = event.position()
        self.anchor, self.drag = pos, "pan"
        if self.edit:
            for i, p in enumerate(self.handles()):
                if (p-pos).manhattanLength() < 25:
                    self.drag = i
                    break
        elif self.view == VIEWS[3] and abs(pos.x()-self.split*self.width()) < 16:
            self.drag = "split"

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self.anchor is None:
            if self.edit and any((pos-p).manhattanLength() < 22 for p in self.handles()):
                self.setCursor(Qt.CrossCursor)
            elif self.view == VIEWS[3] and abs(pos.x()-self.split*self.width()) < 16:
                self.setCursor(Qt.SplitHCursor)
            else:
                if self.page:
                    self.setCursor(Qt.OpenHandCursor)
                else:
                    self.setCursor(Qt.PointingHandCursor if self.drop_box(self.panel()).contains(pos) else Qt.ArrowCursor)
            return
        if isinstance(self.drag, int):
            r = self.content_rect(self.panel(), True)
            clamp = lambda v: min(1., max(0., v))
            self.quad[self.drag] = (clamp((pos.x()-r.x())/r.width()), clamp((pos.y()-r.y())/r.height()))
        elif self.drag == "split":
            self.split = min(.98, max(.02, pos.x()/self.width()))
        else:
            self.pan += pos-self.anchor
        self.anchor = pos
        self.update()

    def mouseReleaseEvent(self, event):
        self.anchor = self.drag = None

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.hover_drop = True
            self.update()

    def dragLeaveEvent(self, event):
        self.hover_drop = False
        self.update()

    def dropEvent(self, event):
        self.hover_drop = False
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.dropped.emit(paths)
            event.acceptProposedAction()
        self.update()

