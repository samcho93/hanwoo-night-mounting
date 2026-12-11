"""승가 박스 검토기 - 폴더의 승가 이미지와 boxes.csv 상자를 보고 고친 뒤 boxes.csv / boxes_all.csv 에 반영한다.

폴더 구성 (night_files_claude_mounting)
  <루트>\\*.jpg, boxes.csv          확신 승가 이미지와 상자
  <루트>\\_애매\\*.jpg, boxes.csv   애매 승가 이미지와 상자
  <루트>\\boxes_all.csv             둘을 합친 상자
수정 기록은 열어 둔 폴더의 boxes_edits.jsonl 에 저장할 때마다 한 줄씩 추가된다 (마지막 줄이 최종).
'반영' 을 누르면 그 폴더의 boxes.csv 와 루트의 boxes_all.csv 를 다시 쓴다 (처음 한 번 *_original.csv 로 원본 보관).

조작
  빈 곳 드래그: 상자 그리기     상자 클릭 + Delete: 상자 지우기     N: 상자 모두 지우기(승가 아님)
  Enter / Space: 저장 + 다음    R: 원래 상자로 되돌리기             ← / →: 이전 / 다음 (저장 안 함)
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
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QMainWindow,
                               QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget)

UNSURE = "_애매"
EDITS = "boxes_edits.jsonl"
GREEN, ORANGE, BLUE = QColor(0, 230, 0), QColor(255, 150, 0), QColor(60, 160, 255)
MARK = {None: "·", "edit": "✎", "ok": "✔", "none": "✘"}


def root_of(folder: Path) -> Path:
    return folder.parent if folder.name == UNSURE else folder


def read_csv(p: Path):
    with open(p, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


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
            p.setPen(QColor(170, 170, 170)); p.drawText(self.rect(), Qt.AlignCenter, "폴더를 여세요 (파일 → 폴더 열기)")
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
    def __init__(self, folder: Path | None):
        super().__init__()
        self.resize(1500, 900)
        self.folder, self.rows, self.names, self.orig, self.edits, self.visible = None, [], [], {}, {}, []
        self._build()
        if folder:
            self.open_folder(folder)
        else:
            self.setWindowTitle("승가 박스 검토기")

    # ---------------------------------------------------------------- UI
    def _build(self):
        m = self.menuBar().addMenu("파일")
        for text, fn in (("폴더 열기...", self.pick_folder), ("확신 폴더(루트) 열기", lambda: self.folder and self.open_folder(root_of(self.folder))),
                         (f"애매 폴더({UNSURE}) 열기", lambda: self.folder and self.open_folder(root_of(self.folder) / UNSURE)),
                         ("boxes.csv · boxes_all.csv 에 반영", self.apply)):
            a = QAction(text, self); a.triggered.connect(fn); m.addAction(a)

        left = QWidget(); lv = QVBoxLayout(left)
        row = QHBoxLayout()
        for text, fn in (("확신 폴더", lambda: self.folder and self.open_folder(root_of(self.folder))),
                         ("애매 폴더", lambda: self.folder and self.open_folder(root_of(self.folder) / UNSURE)),
                         ("다른 폴더...", self.pick_folder)):
            b = QPushButton(text); b.setFocusPolicy(Qt.NoFocus); b.clicked.connect(fn); row.addWidget(b)
        lv.addLayout(row)
        self.where = QLabel(""); self.where.setWordWrap(True); lv.addWidget(self.where)
        self.filter = QComboBox(); self.filter.addItems(["전체", "아직 안 본 것", "저장한 것", "상자를 고친 것", "승가 아님(상자 없음)"])
        self.filter.currentIndexChanged.connect(self._refill); lv.addWidget(self.filter)
        self.listw = QListWidget(); self.listw.currentRowChanged.connect(self.show_current); lv.addWidget(self.listw, 1)
        self.count = QLabel(""); self.count.setWordWrap(True); lv.addWidget(self.count)

        self.canvas = Canvas(); self.canvas.changed.connect(self._dirty)

        right = QWidget(); rv = QVBoxLayout(right)
        self.info = QLabel(""); self.info.setWordWrap(True); rv.addWidget(self.info)
        for text, fn, color in (("저장 + 다음  (Enter)", self.save, "#2e7d32"),
                                ("선택한 상자 지우기  (Delete)", self.canvas.delete_selected, ""),
                                ("상자 모두 지우기 = 승가 아님  (N)", self.canvas.clear, "#c62828"),
                                ("원래 상자로 되돌리기  (R)", self.reset, ""),
                                ("◀ 이전  (←)", lambda: self.step(-1), ""), ("다음 ▶  (→)", lambda: self.step(1), ""),
                                ("boxes.csv · boxes_all.csv 에 반영", self.apply, "#1565c0")):
            b = QPushButton(text); b.setFocusPolicy(Qt.NoFocus); b.setMinimumHeight(40); b.clicked.connect(fn)
            if color:
                b.setStyleSheet(f"background:{color}; color:white; font-weight:bold")
            rv.addWidget(b)
        self.state = QLabel(""); self.state.setWordWrap(True); rv.addWidget(self.state)
        hlp = QLabel("· 상자가 맞으면 Enter (확인으로 저장)\n· 틀린 상자는 클릭 후 Delete, 빠진 승가는 빈 곳을 드래그해 그린 뒤 Enter\n"
                     "· 승가가 아니면 N 후 Enter\n· 저장은 바로 boxes_edits.jsonl 에 기록되고, CSV 에는 '반영'을 눌러야 들어갑니다")
        hlp.setWordWrap(True); hlp.setStyleSheet("color:#555"); rv.addWidget(hlp); rv.addStretch(1)

        sp = QSplitter()
        for w, k in ((left, 0), (self.canvas, 1), (right, 0)):
            sp.addWidget(w); sp.setStretchFactor(sp.count() - 1, k)
        sp.setSizes([330, 900, 270]); self.setCentralWidget(sp)
        for key, fn in (("Return", self.save), ("Space", self.save), ("Delete", self.canvas.delete_selected), ("N", self.canvas.clear),
                        ("R", self.reset), ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1))):
            QShortcut(QKeySequence(key), self, activated=fn)
        self.statusBar()

    # ---------------------------------------------------------------- data
    def pick_folder(self):
        start = str(self.folder) if self.folder else ""
        f = QFileDialog.getExistingDirectory(self, "boxes.csv 가 있는 폴더", start)
        if f:
            self.open_folder(Path(f))

    def open_folder(self, folder: Path):
        folder = Path(folder)
        if not (folder / "boxes.csv").exists():
            QMessageBox.warning(self, "boxes.csv 없음", f"{folder} 에 boxes.csv 가 없습니다."); return
        self.folder = folder
        self.fields, rows = read_csv(folder / "boxes.csv")
        self.orig, self.meta, self.names = {}, {}, []
        for r in rows:
            n = Path(r["file"]).name
            if n not in self.orig:
                self.orig[n] = []; self.meta[n] = r; self.names.append(n)
            if r["x1"] not in ("", None):
                self.orig[n].append([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
        self.edits = {}
        ep = folder / EDITS
        if ep.exists():
            for line in open(ep, encoding="utf-8"):
                if line.strip():
                    e = json.loads(line); self.edits[e["file"]] = e
        kind = "애매" if folder.name == UNSURE else "확신"
        self.setWindowTitle(f"승가 박스 검토기 - {kind} 폴더 ({folder})")
        self.where.setText(f"<b>{kind} 폴더</b><br>{folder}")
        self._refill()

    def _status(self, n):
        e = self.edits.get(n)
        if e is None:
            return None
        if not e["boxes"]:
            return "none"
        return "edit" if e["boxes"] != self.orig.get(n) else "ok"

    def _keep(self, n):
        f, s = self.filter.currentText(), self._status(n)
        return {"전체": True, "아직 안 본 것": s is None, "저장한 것": s is not None, "상자를 고친 것": s == "edit",
                "승가 아님(상자 없음)": s == "none"}[f]

    def _text(self, n):
        return f"{MARK[self._status(n)]} {n[:-4]}"

    def _refill(self):
        cur = self._cur()
        self.visible = [n for n in self.names if self._keep(n)]
        self.listw.blockSignals(True); self.listw.clear()
        self.listw.setUpdatesEnabled(False); self.listw.addItems([self._text(n) for n in self.visible]); self.listw.setUpdatesEnabled(True)
        self.listw.blockSignals(False)
        self._count()
        if cur in self.visible:
            self.listw.setCurrentRow(self.visible.index(cur))
        elif self.visible:
            self.listw.setCurrentRow(0)
        else:
            self.canvas.set_item(None, [])

    def _count(self):
        st = [self._status(n) for n in self.names]
        self.count.setText(f"표시 {len(self.visible)} / 전체 {len(self.names)}\n저장 {sum(s is not None for s in st)} "
                           f"(확인 {st.count('ok')} · 상자 수정 {st.count('edit')} · 승가 아님 {st.count('none')})")

    def _cur(self):
        r = self.listw.currentRow()
        return self.visible[r] if 0 <= r < len(self.visible) else None

    def show_current(self, *_):
        n = self._cur()
        if n is None:
            return
        img = QImage(str(self.folder / n))
        e = self.edits.get(n)
        self.canvas.set_item(img if not img.isNull() else None, e["boxes"] if e else self.orig.get(n, []))
        m = self.meta[n]
        conf = f" · 검출 점수 {float(m['conf']):.2f}" if m.get("conf") else ""
        prior = "아직 안 봄" if e is None else f"저장됨 ({e['time']})"
        self.info.setText(f"<b>{n}</b><br>영상 {m.get('video', '')}<br>프레임 {m.get('frame', '')}{conf}<br>상자 출처: {m.get('box_source', '')}<br>{prior}")
        self._dirty()

    def _dirty(self):
        self.state.setText(f"현재 상자 {len(self.canvas.boxes)}개 (원래 {len(self.orig.get(self._cur(), []))}개)")

    def reset(self):
        n = self._cur()
        if n:
            self.canvas.set_item(self.canvas.image, self.orig.get(n, [])); self._dirty()

    def step(self, d):
        r = self.listw.currentRow() + d
        if 0 <= r < self.listw.count():
            self.listw.setCurrentRow(r)

    def save(self):
        n = self._cur()
        if n is None:
            return
        rec = {"file": n, "boxes": [[round(v, 1) for v in b] for b in self.canvas.boxes], "time": dt.datetime.now().isoformat(timespec="seconds")}
        with open(self.folder / EDITS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.edits[n] = rec
        row = self.listw.currentRow()
        self.statusBar().showMessage(f"저장: {n} (상자 {len(rec['boxes'])}개)")
        if self.filter.currentText() == "전체":
            self.listw.item(row).setText(self._text(n)); self._count()
            if row + 1 < self.listw.count():
                self.listw.setCurrentRow(row + 1)
        else:
            self._refill()
            if self.listw.count():
                self.listw.setCurrentRow(min(row, self.listw.count() - 1))

    # ---------------------------------------------------------------- apply to CSV
    def _rows_for(self, n, rel):
        """CSV rows for one image after edits (one row per box; no box -> one row with empty box, box_source=removed)"""
        base = dict(self.meta[n]); base["file"] = rel
        e = self.edits.get(n)
        if e is None:
            return None                                  # unchanged: keep the original rows
        out = []
        W, H = float(base.get("img_w") or 0), float(base.get("img_h") or 0)
        same = e["boxes"] == self.orig.get(n)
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
            for k in ("x1", "y1", "x2", "y2", "cx_norm", "cy_norm", "w_norm", "h_norm", "conf"):
                r[k] = ""
            r.update(box_source="removed", reviewed="승가 아님")
            out.append(r)
        return out

    def _rewrite(self, path: Path, prefix: str):
        """rewrite one CSV: rows of images in this folder that were saved are replaced"""
        fields, rows = read_csv(path)
        if "reviewed" not in fields:
            fields = fields + ["reviewed"]
        backup = path.with_name(path.stem + "_original.csv")
        if not backup.exists():
            shutil.copy2(path, backup)
        out, done, changed = [], set(), 0
        for r in rows:
            rel = r["file"]
            n = Path(rel).name
            mine = rel == prefix + n                     # row belongs to the open folder
            new = self._rows_for(n, rel) if mine and n in self.edits else None
            if new is None:
                r.setdefault("reviewed", ""); out.append(r); continue
            if n not in done:
                out.extend(new); done.add(n); changed += 1
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(out)
        os.replace(tmp, path)
        return changed

    def apply(self):
        if not self.folder:
            return
        if not self.edits:
            QMessageBox.information(self, "반영", "저장한 수정이 없습니다."); return
        root = root_of(self.folder)
        prefix = f"{UNSURE}/" if self.folder.name == UNSURE else ""
        targets = [self.folder / "boxes.csv"] + ([root / "boxes_all.csv"] if (root / "boxes_all.csv").exists() else [])
        if QMessageBox.question(self, "반영", f"저장한 수정 {len(self.edits)}장을 다음 파일에 반영합니다.\n" +
                                "\n".join(str(t) for t in targets) + "\n\n(처음 한 번 *_original.csv 로 원본을 보관합니다)") != QMessageBox.Yes:
            return
        try:
            res = [f"{t.name}: {self._rewrite(t, prefix)}장" for t in targets]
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
        here = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
        folder = here if (here / "boxes.csv").exists() else None
    w = Viewer(folder); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
