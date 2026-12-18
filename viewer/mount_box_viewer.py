"""승가 박스 검토기 - 승가 이미지와 boxes.csv 상자를 보고 고친 뒤 boxes.csv / boxes_all.csv 에 반영한다.

폴더 구성 (night_files_claude_mounting)
  <루트>\\*.jpg, boxes.csv          확신 승가 이미지와 상자
  <루트>\\_애매\\*.jpg, boxes.csv   애매 승가 이미지와 상자
  <루트>\\boxes_all.csv             둘을 합친 상자
CSV 의 file 열은 루트 기준 경로 (확신: 이름, 애매: _애매/이름).
수정 기록은 이미지가 있는 폴더의 boxes_edits.jsonl 에 저장할 때마다 한 줄씩 추가된다 (마지막 줄이 최종).
'반영' 을 누르면 열린 폴더의 boxes.csv 와 루트의 boxes_all.csv 를 다시 쓴다 (처음 한 번 *_original.csv 로 원본 보관).

보기: 확신 / 애매 / 확신+애매 함께,  목록 필터: 전체 / 라벨링한 것(저장한 것) / 상자 있는 것 / ...

조작
  빈 곳 드래그: 상자 그리기     상자 클릭 + Delete: 상자 지우기     N: 상자 모두 지우기(승가 아님)
  Enter / Space: 저장 + 다음    R: 원래 상자로 되돌리기             ← / →: 이전 / 다음 (저장 안 함)
  D: 새 모델로 검출 (지금 이미지의 상자를 모델이 찾은 상자로 바꿈, 저장은 Enter)

검출 모델: exe(또는 이 파일) 옆의 mounting_model.onnx, 없으면 exe 에 넣어 둔 모델 (YOLOv8n ONNX, onnxruntime CPU).
상자 규칙: 점수 0.25 이상 상자 전부, 없으면 0.05 이상 중 가장 높은 상자 하나 (redetect_unlabeled.py 와 같음).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QMainWindow,
                               QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget)

UNSURE = "_애매"
EDITS = "boxes_edits.jsonl"
GREEN, BLUE = QColor(0, 230, 0), QColor(60, 160, 255)
MARK = {None: "·", "edit": "✎", "ok": "✔", "none": "✘"}
REVIEWED = {"확인": "ok", "수정": "edit", "승가 아님": "none"}
FILTERS = ["전체", "라벨링한 것 (저장한 것)", "상자 있는 것", "아직 안 본 것", "상자를 고친 것", "승가 아님 (상자 없음)",
           "라벨링한 것 중 상자 있는 것"]
VIEWS = {"sure": "확신 폴더", "unsure": "애매 폴더", "both": "확신 + 애매 함께"}
MODEL_NAME = "mounting_model.onnx"
DET_HI, DET_LO, DET_IOU = 0.25, 0.05, 0.7


def model_path():
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    cands = [base / MODEL_NAME] + ([Path(sys._MEIPASS) / MODEL_NAME] if hasattr(sys, "_MEIPASS") else [])
    return next((p for p in cands if p.exists()), None)


class Detector:
    """YOLOv8 one-class ONNX model: letterbox to the model input size (gray 114), output (1, 5, N) = cx, cy, w, h, score"""

    def __init__(self, path: Path):
        import numpy as np
        import onnxruntime as ort
        self.np, self.path = np, path
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        i = self.sess.get_inputs()[0]
        self.inp, (self.Hs, self.Ws) = i.name, i.shape[2:]

    def __call__(self, img: QImage):
        np, Ws, Hs = self.np, self.Ws, self.Hs
        W, H = img.width(), img.height()
        r = min(Ws / W, Hs / H)
        nw, nh = round(W * r), round(H * r)
        left, top = int(round((Ws - nw) / 2 - 0.1)), int(round((Hs - nh) / 2 - 0.1))
        pad = QImage(Ws, Hs, QImage.Format_RGB888); pad.fill(QColor(114, 114, 114))
        p = QPainter(pad); p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(QRectF(left, top, nw, nh), img.convertToFormat(QImage.Format_RGB888)); p.end()
        a = np.frombuffer(pad.constBits(), np.uint8).reshape(Hs, pad.bytesPerLine())[:, :Ws * 3].reshape(Hs, Ws, 3)
        x = np.ascontiguousarray(a.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]
        sc = out[4]; m = sc >= DET_LO
        b, sc = out[:4, m].T, sc[m]
        xy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xy[:, [0, 2]] = ((xy[:, [0, 2]] - left) / r).clip(0, W)
        xy[:, [1, 3]] = ((xy[:, [1, 3]] - top) / r).clip(0, H)
        order, keep = sc.argsort()[::-1], []
        area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        while order.size:
            i = order[0]; keep.append(i)
            ix1 = np.maximum(xy[i, 0], xy[order[1:], 0]); iy1 = np.maximum(xy[i, 1], xy[order[1:], 1])
            ix2 = np.minimum(xy[i, 2], xy[order[1:], 2]); iy2 = np.minimum(xy[i, 3], xy[order[1:], 3])
            inter = (ix2 - ix1).clip(0) * (iy2 - iy1).clip(0)
            order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < DET_IOU]
        return [(float(sc[i]), [round(float(v), 1) for v in xy[i]]) for i in keep]

    def boxes(self, img: QImage):
        d = self(img)
        hi = [x for x in d if x[0] >= DET_HI]
        return hi or d[:1]


def root_of(folder: Path) -> Path:
    return folder.parent if folder.name == UNSURE else folder


def read_csv(p: Path):
    with open(p, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def key_of(rel: str) -> str:
    return rel.replace("\\", "/")


class Canvas(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.image, self.boxes, self.sel, self._drag = None, [], None, None
        self.setMinimumSize(640, 480)

    def set_item(self, img: QImage | None, boxes):
        self.image, self.boxes, self.sel, self._drag = img, [list(b) for b in boxes], None, None
        self.update()

    def _geom(self):
        W, H = self.image.width(), self.image.height()
        s = min(self.width() / W, self.height() / H)
        return s, (self.width() - W * s) / 2, (self.height() - H * s) / 2

    def _to_img(self, pt):
        s, ox, oy = self._geom()
        return (pt.x() - ox) / s, (pt.y() - oy) / s

    def mousePressEvent(self, e):
        if self.image is None:
            return
        x, y = self._to_img(e.position())
        hits = [i for i, b in enumerate(self.boxes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        if hits:
            self.sel = min(hits, key=lambda i: (self.boxes[i][2] - self.boxes[i][0]) * (self.boxes[i][3] - self.boxes[i][1]))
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
        W, H = self.image.width(), self.image.height()
        b = [max(0, min(x1, x2)), max(0, min(y1, y2)), min(W, max(x1, x2)), min(H, max(y1, y2))]
        if b[2] - b[0] > 6 and b[3] - b[1] > 6:
            self.boxes.append([round(v, 1) for v in b]); self.sel = len(self.boxes) - 1
            self.changed.emit()
        self.update()

    def delete_selected(self):
        if self.sel is not None:
            self.boxes.pop(self.sel); self.sel = None
            self.changed.emit(); self.update()

    def clear(self):
        self.boxes, self.sel = [], None
        self.changed.emit(); self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 26, 30))
        if self.image is None:
            p.setPen(QColor(170, 170, 170)); p.drawText(self.rect(), Qt.AlignCenter, "표시할 이미지가 없습니다")
            return
        s, ox, oy = self._geom()
        p.drawImage(QRectF(ox, oy, self.image.width() * s, self.image.height() * s), self.image)
        for i, b in enumerate(self.boxes):
            p.setPen(QPen(GREEN, 4 if i == self.sel else 2)); p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(ox + b[0] * s, oy + b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s))
        if self._drag:
            x1, y1, x2, y2 = self._drag
            p.setPen(QPen(BLUE, 2, Qt.DashLine))
            p.drawRect(QRectF(ox + min(x1, x2) * s, oy + min(y1, y2) * s, abs(x2 - x1) * s, abs(y2 - y1) * s))


class Viewer(QMainWindow):
    def __init__(self, root: Path | None, view="sure"):
        super().__init__()
        self.resize(1500, 900)
        self.root, self.view, self.keys, self.visible = None, view, [], []
        self.orig, self.meta, self.edits = {}, {}, {}
        self.detector = None
        self._build()
        if root:
            self.open_root(root, view)
        else:
            self.setWindowTitle("승가 박스 검토기")

    # ---------------------------------------------------------------- UI
    def _build(self):
        m = self.menuBar().addMenu("파일")
        for text, fn in (("폴더 열기...", self.pick_folder), ("boxes.csv · boxes_all.csv 에 반영", self.apply)):
            a = QAction(text, self); a.triggered.connect(fn); m.addAction(a)
        vm = self.menuBar().addMenu("보기")
        grp = QActionGroup(self)
        self.view_acts = {}
        for k, text in VIEWS.items():
            a = QAction(text, self, checkable=True); a.triggered.connect(lambda _=False, k=k: self.set_view(k))
            grp.addAction(a); vm.addAction(a); self.view_acts[k] = a
        vm.addSeparator()
        for text in FILTERS:
            a = QAction(f"목록: {text}", self); a.triggered.connect(lambda _=False, t=text: self.filter.setCurrentText(t)); vm.addAction(a)

        left = QWidget(); lv = QVBoxLayout(left)
        row = QHBoxLayout()
        for k in VIEWS:
            b = QPushButton({"sure": "확신", "unsure": "애매", "both": "확신+애매"}[k]); b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, k=k: self.set_view(k)); row.addWidget(b)
        b = QPushButton("다른 폴더..."); b.setFocusPolicy(Qt.NoFocus); b.clicked.connect(self.pick_folder); row.addWidget(b)
        lv.addLayout(row)
        self.where = QLabel(""); self.where.setWordWrap(True); lv.addWidget(self.where)
        self.filter = QComboBox(); self.filter.addItems(FILTERS); self.filter.setFocusPolicy(Qt.NoFocus)
        self.filter.currentIndexChanged.connect(self._refill); lv.addWidget(self.filter)
        b = QPushButton("라벨링한 이미지만 보기"); b.setFocusPolicy(Qt.NoFocus)
        b.setStyleSheet("background:#6a1b9a; color:white; font-weight:bold")
        b.clicked.connect(lambda: self.filter.setCurrentText(FILTERS[1])); lv.addWidget(b)
        b = QPushButton("라벨링한 것 중 상자 있는 것만 보기"); b.setFocusPolicy(Qt.NoFocus)
        b.setStyleSheet("background:#00695c; color:white; font-weight:bold")
        b.clicked.connect(lambda: self.filter.setCurrentText(FILTERS[6])); lv.addWidget(b)
        self.listw = QListWidget(); self.listw.currentRowChanged.connect(self.show_current); lv.addWidget(self.listw, 1)
        self.count = QLabel(""); self.count.setWordWrap(True); lv.addWidget(self.count)

        self.canvas = Canvas(); self.canvas.changed.connect(self._dirty)

        right = QWidget(); rv = QVBoxLayout(right)
        self.info = QLabel(""); self.info.setWordWrap(True); rv.addWidget(self.info)
        for text, fn, color in (("저장 + 다음  (Enter)", self.save, "#2e7d32"),
                                ("선택한 상자 지우기  (Delete)", self.canvas.delete_selected, ""),
                                ("상자 모두 지우기 = 승가 아님  (N)", self.canvas.clear, "#c62828"),
                                ("원래 상자로 되돌리기  (R)", self.reset, ""),
                                ("새 모델로 검출  (D)", self.detect, "#ef6c00"),
                                ("◀ 이전  (←)", lambda: self.step(-1), ""), ("다음 ▶  (→)", lambda: self.step(1), ""),
                                ("boxes.csv · boxes_all.csv 에 반영", self.apply, "#1565c0")):
            b = QPushButton(text); b.setFocusPolicy(Qt.NoFocus); b.setMinimumHeight(40); b.clicked.connect(fn)
            if color:
                b.setStyleSheet(f"background:{color}; color:white; font-weight:bold")
            rv.addWidget(b)
        self.state = QLabel(""); self.state.setWordWrap(True); rv.addWidget(self.state)
        hlp = QLabel("· 상자가 맞으면 → 로 넘기거나 Enter (확인으로 저장)\n· 틀린 상자는 클릭 후 Delete, 빠진 승가는 빈 곳을 드래그해 그린 뒤 Enter\n"
                     "· 승가가 아니면 N 후 Enter\n· D: 새 모델로 다시 검출해 상자를 바꿈 (맞으면 Enter)\n· 저장은 바로 boxes_edits.jsonl 에 기록되고, CSV 에는 '반영'을 눌러야 들어갑니다\n"
                     "· 목록 표시: ✔ 확인  ✎ 상자 수정  ✘ 승가 아님  · 아직 안 봄")
        hlp.setWordWrap(True); hlp.setStyleSheet("color:#555"); rv.addWidget(hlp); rv.addStretch(1)

        sp = QSplitter()
        for w, k in ((left, 0), (self.canvas, 1), (right, 0)):
            sp.addWidget(w); sp.setStretchFactor(sp.count() - 1, k)
        sp.setSizes([360, 870, 270]); self.setCentralWidget(sp)
        for key, fn in (("Return", self.save), ("Space", self.save), ("Delete", self.canvas.delete_selected), ("N", self.canvas.clear),
                        ("R", self.reset), ("D", self.detect), ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1))):
            QShortcut(QKeySequence(key), self, activated=fn)
        self.statusBar()

    # ---------------------------------------------------------------- data
    def pick_folder(self):
        f = QFileDialog.getExistingDirectory(self, "boxes.csv 가 있는 폴더", str(self.root or ""))
        if f:
            f = Path(f)
            self.open_root(root_of(f), "unsure" if f.name == UNSURE else "sure")

    def _folders(self):
        r = self.root
        return {"sure": [r], "unsure": [r / UNSURE], "both": [r, r / UNSURE]}[self.view]

    def set_view(self, view):
        if self.root:
            self.open_root(self.root, view)

    def open_root(self, root: Path, view="sure"):
        root = Path(root)
        folders = {"sure": [root], "unsure": [root / UNSURE], "both": [root, root / UNSURE]}[view]
        folders = [f for f in folders if (f / "boxes.csv").exists()]
        if not folders:
            QMessageBox.warning(self, "boxes.csv 없음", f"{root} 에 boxes.csv 가 없습니다.")
            return
        cur = self._cur()
        self.root, self.view = root, view
        self.orig, self.meta, self.edits, self.keys, self.csvlab = {}, {}, {}, [], {}
        for folder in folders:
            prefix = f"{UNSURE}/" if folder.name == UNSURE else ""
            src = folder / "boxes_original.csv"      # boxes before any 반영 = the baseline the edits are compared to
            _, rows = read_csv(src if src.exists() else folder / "boxes.csv")
            for r in rows:
                k = key_of(r["file"])
                if k not in self.orig:
                    self.orig[k] = []; self.meta[k] = r; self.keys.append(k)
                if r["x1"] not in ("", None):
                    self.orig[k].append([float(r[c]) for c in ("x1", "y1", "x2", "y2")])
            if src.exists():                         # labels already written into boxes.csv (reviewed column)
                cur_rows, lab = read_csv(folder / "boxes.csv")[1], {}
                for r in cur_rows:
                    st = REVIEWED.get(r.get("reviewed") or "")
                    if st:
                        k = key_of(r["file"]); b = lab.setdefault(k, [st, []])
                        if r["x1"] not in ("", None):
                            b[1].append([float(r[c]) for c in ("x1", "y1", "x2", "y2")])
                self.csvlab.update(lab)
            ep = folder / EDITS
            if ep.exists():
                for line in open(ep, encoding="utf-8"):
                    if line.strip():
                        e = json.loads(line); self.edits[prefix + e["file"]] = e
        self.view_acts[view].setChecked(True)
        names = " + ".join("애매" if f.name == UNSURE else "확신" for f in folders)
        self.setWindowTitle(f"승가 박스 검토기 - {names} ({root})")
        self.where.setText(f"<b>{names}</b><br>{root}")
        self._refill(keep=cur)

    def _boxes(self, k):
        e = self.edits.get(k)
        if e:
            return e["boxes"]
        return self.csvlab[k][1] if k in self.csvlab else self.orig.get(k, [])

    def _status(self, k):
        e = self.edits.get(k)
        if e is None:
            return self.csvlab[k][0] if k in self.csvlab else None
        if not e["boxes"]:
            return "none"
        return "edit" if e["boxes"] != self.orig.get(k) else "ok"

    def _keep(self, k):
        f, s = self.filter.currentText(), self._status(k)
        return {FILTERS[0]: True, FILTERS[1]: s is not None, FILTERS[2]: bool(self._boxes(k)), FILTERS[3]: s is None,
                FILTERS[4]: s == "edit", FILTERS[5]: not self._boxes(k), FILTERS[6]: s is not None and bool(self._boxes(k))}[f]

    def _text(self, k):
        tag = "[애매] " if k.startswith(UNSURE + "/") and self.view == "both" else ""
        return f"{MARK[self._status(k)]} {tag}{Path(k).stem}"

    def _refill(self, *_, keep=None):
        cur = keep if keep is not None else self._cur()
        self.visible = [k for k in self.keys if self._keep(k)]
        self.listw.blockSignals(True); self.listw.clear()
        self.listw.setUpdatesEnabled(False); self.listw.addItems([self._text(k) for k in self.visible]); self.listw.setUpdatesEnabled(True)
        self.listw.blockSignals(False)
        self._count()
        if cur in self.visible:
            self.listw.setCurrentRow(self.visible.index(cur))
        elif self.visible:
            self.listw.setCurrentRow(0)
        else:
            self.canvas.set_item(None, []); self.info.setText(""); self._dirty()

    def _count(self):
        st = [self._status(k) for k in self.keys]
        self.count.setText(f"표시 {len(self.visible)} / 전체 {len(self.keys)}\n라벨링(저장) {sum(s is not None for s in st)} "
                           f"(확인 {st.count('ok')} · 상자 수정 {st.count('edit')} · 승가 아님 {st.count('none')})")

    def _cur(self):
        r = self.listw.currentRow() if hasattr(self, "listw") else -1
        return self.visible[r] if 0 <= r < len(self.visible) else None

    def show_current(self, *_):
        k = self._cur()
        if k is None:
            return
        img = QImage(str(self.root / k))
        self.canvas.set_item(img if not img.isNull() else None, self._boxes(k))
        m, e = self.meta[k], self.edits.get(k)
        conf = f" · 검출 점수 {float(m['conf']):.2f}" if m.get("conf") else ""
        kind = "애매" if k.startswith(UNSURE + "/") else "확신"
        prior = f"라벨링함 ({e['time']})" if e else ("라벨링함 (boxes.csv 에 반영됨)" if k in self.csvlab else "아직 안 봄")
        self.info.setText(f"<b>{Path(k).name}</b><br>{kind} 폴더<br>영상 {m.get('video', '')}<br>프레임 {m.get('frame', '')}{conf}"
                          f"<br>상자 출처: {m.get('box_source', '')}<br>{prior}")
        self._dirty()

    def _dirty(self):
        self.state.setText(f"현재 상자 {len(self.canvas.boxes)}개 (원래 {len(self.orig.get(self._cur(), []))}개)")

    def reset(self):
        k = self._cur()
        if k:
            self.canvas.set_item(self.canvas.image, self.orig.get(k, [])); self._dirty()

    def detect(self):
        if self._cur() is None or self.canvas.image is None:
            return
        if self.detector is None:
            p = model_path()
            if p is None:
                QMessageBox.warning(self, "모델 없음", f"{MODEL_NAME} 을 찾지 못했습니다. exe 옆에 두세요."); return
            try:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                self.detector = Detector(p)
            except Exception as ex:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "모델 열기 실패", str(ex)); return
            QApplication.restoreOverrideCursor()
        d = self.detector.boxes(self.canvas.image)
        if not d:
            self.statusBar().showMessage("새 모델: 찾은 상자 없음 (점수 0.05 이상 없음) - 상자는 그대로 둡니다"); return
        self.canvas.set_item(self.canvas.image, [b for _, b in d]); self._dirty()
        self.statusBar().showMessage(f"새 모델: 상자 {len(d)}개 (점수 {', '.join(f'{c:.2f}' for c, _ in d)}) - 맞으면 Enter 로 저장")

    def step(self, d):
        r = self.listw.currentRow() + d
        if 0 <= r < self.listw.count():
            self.listw.setCurrentRow(r)

    def save(self):
        k = self._cur()
        if k is None:
            return
        folder = (self.root / k).parent
        rec = {"file": Path(k).name, "boxes": [[round(v, 1) for v in b] for b in self.canvas.boxes],
               "time": dt.datetime.now().isoformat(timespec="seconds")}
        with open(folder / EDITS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.edits[k] = rec
        row = self.listw.currentRow()
        self.statusBar().showMessage(f"저장: {Path(k).name} (상자 {len(rec['boxes'])}개)")
        if self._keep(k):           # still in this list: update only this row (rebuilding a long list is slow)
            self.listw.item(row).setText(self._text(k)); self._count()
            if row + 1 < self.listw.count():
                self.listw.setCurrentRow(row + 1)
        else:
            self._refill()
            if self.listw.count():
                self.listw.setCurrentRow(min(row, self.listw.count() - 1))

    # ---------------------------------------------------------------- apply to CSV
    def _rows_for(self, k):
        """CSV rows for one image after edits (one row per box; no box -> one row with empty box, box_source=removed)"""
        base, e = dict(self.meta[k]), self.edits[k]
        out = []
        W, H = float(base.get("img_w") or 0), float(base.get("img_h") or 0)
        same = e["boxes"] == self.orig.get(k)
        for b in e["boxes"]:
            r = dict(base)
            r.update(x1=b[0], y1=b[1], x2=b[2], y2=b[3])
            if W and H:
                r.update(cx_norm=round((b[0] + b[2]) / 2 / W, 5), cy_norm=round((b[1] + b[3]) / 2 / H, 5),
                         w_norm=round((b[2] - b[0]) / W, 5), h_norm=round((b[3] - b[1]) / H, 5))
            if not same:
                r.update(conf="", box_source="manual")
            r["reviewed"] = "확인" if same else "수정"
            out.append(r)
        if not out:
            r = dict(base)
            for c in ("x1", "y1", "x2", "y2", "cx_norm", "cy_norm", "w_norm", "h_norm", "conf"):
                r[c] = ""
            r.update(box_source="removed", reviewed="승가 아님")
            out.append(r)
        return out

    def _rewrite(self, path: Path):
        """rewrite one CSV: rows of images that have a saved edit are replaced"""
        fields, rows = read_csv(path)
        if "reviewed" not in fields:
            fields = fields + ["reviewed"]
        backup = path.with_name(path.stem + "_original.csv")
        if not backup.exists():
            shutil.copy2(path, backup)
        out, done = [], set()
        for r in rows:
            k = key_of(r["file"])
            if k not in self.edits:
                r.setdefault("reviewed", ""); out.append(r); continue
            if k not in done:
                out.extend(self._rows_for(k)); done.add(k)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(out)
        os.replace(tmp, path)
        return len(done)

    def apply(self):
        if not self.root:
            return
        if not self.edits:
            QMessageBox.information(self, "반영", "저장한 수정이 없습니다."); return
        targets = [f / "boxes.csv" for f in self._folders() if (f / "boxes.csv").exists()]
        if (self.root / "boxes_all.csv").exists():
            targets.append(self.root / "boxes_all.csv")
        if QMessageBox.question(self, "반영", f"저장한 수정 {len(self.edits)}장을 다음 파일에 반영합니다.\n" +
                                "\n".join(str(t) for t in targets) + "\n\n(처음 한 번 *_original.csv 로 원본을 보관합니다)") != QMessageBox.Yes:
            return
        try:
            res = [f"{t.relative_to(self.root)}: {self._rewrite(t)}장" for t in targets]
        except PermissionError as ex:
            QMessageBox.critical(self, "반영 실패", f"파일이 다른 프로그램(엑셀 등)에서 열려 있는지 확인하세요.\n{ex}"); return
        QMessageBox.information(self, "반영 완료", "\n".join(res))
        self.statusBar().showMessage("반영 완료: " + ", ".join(res))


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("맑은 고딕", 10))
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    else:
        folder = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    root = root_of(folder) if (folder / "boxes.csv").exists() else None
    view = "unsure" if folder.name == UNSURE else "both"
    w = Viewer(root, view); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
