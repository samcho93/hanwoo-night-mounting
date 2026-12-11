"""Box canvas (from hims_verifier/label_tool.py): shows an image with boxes; drag to draw, click to select."""
import cv2
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

COLORS = {"mounting": QColor(0, 230, 0), "overlap": QColor(255, 150, 0)}


class Canvas(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.image, self.boxes, self.sel = None, [], None
        self.draw_cls = "mounting"
        self._drag = None
        self.setMinimumSize(720, 480)
        self.setMouseTracking(True)

    def set_item(self, bgr, boxes):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.boxes, self.sel, self._drag = [dict(b) for b in boxes], None, None
        self.update()

    def _geom(self):
        W, Hh = self.image.width(), self.image.height()
        s = min(self.width() / W, self.height() / Hh)
        return s, (self.width() - W * s) / 2, (self.height() - Hh * s) / 2

    def _to_img(self, pt):
        s, ox, oy = self._geom()
        return (pt.x() - ox) / s, (pt.y() - oy) / s

    def mousePressEvent(self, e):
        if self.image is None:
            return
        x, y = self._to_img(e.position())
        hits = [i for i, b in enumerate(self.boxes) if b["xyxy"][0] <= x <= b["xyxy"][2] and b["xyxy"][1] <= y <= b["xyxy"][3]]
        if hits:   # smallest box under the cursor
            self.sel = min(hits, key=lambda i: (self.boxes[i]["xyxy"][2] - self.boxes[i]["xyxy"][0]) * (self.boxes[i]["xyxy"][3] - self.boxes[i]["xyxy"][1]))
            self._drag = None
        else:
            self.sel, self._drag = None, (x, y, x, y)
        self.update()

    def mouseMoveEvent(self, e):
        if self._drag:
            x, y = self._to_img(e.position())
            self._drag = (self._drag[0], self._drag[1], x, y)
            self.update()

    def mouseReleaseEvent(self, e):
        if not self._drag:
            return
        x1, y1, x2, y2 = self._drag
        self._drag = None
        W, Hh = self.image.width(), self.image.height()
        b = [max(0, min(x1, x2)), max(0, min(y1, y2)), min(W, max(x1, x2)), min(Hh, max(y1, y2))]
        if b[2] - b[0] > 8 and b[3] - b[1] > 8:
            self.boxes.append({"cls": self.draw_cls, "xyxy": [round(v, 1) for v in b], "state": "drawn"})
            self.sel = len(self.boxes) - 1
            self.changed.emit()
        self.update()

    def set_class(self, cls):
        self.draw_cls = cls
        if self.sel is not None:
            self.boxes[self.sel]["cls"] = cls
            self.boxes[self.sel]["state"] = "edited"
            self.changed.emit()
        self.update()

    def delete_selected(self):
        if self.sel is not None:
            self.boxes.pop(self.sel)
            self.sel = None
            self.changed.emit()
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 26, 30))
        if self.image is None:
            p.setPen(QColor(170, 170, 170))
            p.drawText(self.rect(), Qt.AlignCenter, "Open a review list")
            return
        s, ox, oy = self._geom()
        p.drawImage(QRectF(ox, oy, self.image.width() * s, self.image.height() * s), self.image)
        f = QFont("Arial")
        f.setPixelSize(14)
        p.setFont(f)
        for i, b in enumerate(self.boxes):
            x1, y1, x2, y2 = b["xyxy"]
            r = QRectF(ox + x1 * s, oy + y1 * s, (x2 - x1) * s, (y2 - y1) * s)
            c = COLORS[b["cls"]]
            pen = QPen(c, 4 if i == self.sel else 2, Qt.DashLine if b.get("state") == "proposal" else Qt.SolidLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            tag = ("Mounting" if b["cls"] == "mounting" else "Overlap") + ("?" if b.get("state") == "proposal" else "")
            p.fillRect(QRectF(r.left(), r.top() - 18, 9 * len(tag) + 8, 18), c)
            p.setPen(Qt.black)
            p.drawText(QRectF(r.left() + 4, r.top() - 18, 9 * len(tag) + 8, 18), Qt.AlignVCenter, tag)
        if self._drag:
            x1, y1, x2, y2 = self._drag
            p.setPen(QPen(COLORS[self.draw_cls], 2, Qt.DotLine))
            p.drawRect(QRectF(ox + min(x1, x2) * s, oy + min(y1, y2) * s, abs(x2 - x1) * s, abs(y2 - y1) * s))


