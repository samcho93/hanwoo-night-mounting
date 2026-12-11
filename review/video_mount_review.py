"""야간 동영상 승가 검토 도구 - 검출된 승가 구간의 오탐과 놓친 승가(미탐)를 확인하고 고친다 (PySide6).

label_tool.py 의 상자 화면(Canvas)과 저장 방식(.labels.jsonl 에 한 줄씩 추가, 마지막 줄이 최종)을 그대로 쓴다.
검토 단위는 '구간'(한 동영상 안에서 승가가 이어지는 프레임 묶음)이다.

  검출된 구간   video_mount_detect.py 결과 중 프레임으로 저장된 구간 -> 맞는지(오탐 여부) 확인
  미탐 후보     검출 점수가 기준보다 낮아 저장되지 않은 구간(conf 0.10 이상) -> 실제 승가인지 확인
  검출 없음     승가 구간이 하나도 없는 동영상 -> 놓친 승가가 있는지 훑어보기

조작 (버튼과 같은 단축키)
  Enter  승가 맞음 + 다음        X  승가 아님(오탐) + 다음        U  모르겠음 + 다음
  [ / ]  구간 시작 / 끝을 현재 프레임으로                          , / .  이전 / 다음 프레임    P  재생/정지
  빈 곳 드래그  승가 상자 그리기 (미탐 표시)    상자 클릭 + Delete  상자 지우기    PgUp / PgDn  이전 / 다음 항목

usage
  python video_mount_review.py build    검토 목록 만들기 (_detections.csv.gz 필요: video_mount_detect.py)
  python video_mount_review.py          검토 도구 실행
  python video_mount_review.py apply    검토 결과를 저장 폴더에 반영 (오탐 프레임은 _false_positive 로 이동, 미탐 구간 프레임 추가)
"""
from __future__ import annotations

import csv
import datetime as dt
import getpass
import gzip
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2

SRC = Path(r"E:\Video\night_files")
DST = Path(r"E:\Video\night_files_mounting_frames")
REVIEW = DST / "_review" / "review.json"
LOW, PEAK, MINLEN, GAP, CAND = 0.25, 0.5, 3, 2, 0.10      # same rule as the extraction, CAND = lowest conf for a miss candidate
KIND_KO = {"detected": "검출됨", "candidate": "미탐 후보", "nohit": "검출 없음", "manual": "직접 추가한 미탐"}


def labels_path(review: Path = REVIEW) -> Path:
    return review.with_name(review.stem + ".labels.jsonl")


def latest_labels(review: Path = REVIEW) -> dict:
    out = {}
    p = labels_path(review)
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def manual_items(lab: dict) -> list:
    """missed-mounting segments a person added by hand (kept in the labels file, so a rebuild does not lose them)"""
    return [r["item"] for r in lab.values() if r.get("item")]


def runs(frames, gap=GAP):
    """consecutive frame indices (gaps of <= gap frames merged) -> [(a, b)]"""
    out, s, last = [], None, None
    for i in sorted(frames):
        if s is None:
            s = i
        elif i - last > gap + 1:
            out.append((s, last)); s = i
        last = i
    if s is not None:
        out.append((s, last))
    return out


def full_cache() -> bool:
    """True when video_mount_detect.py has finished for every video (all-frame scores, needed for miss candidates)"""
    try:
        n = sum(1 for _ in open(DST / "_videos.csv", encoding="utf-8-sig")) - 1
        return n > 0 and n == sum(1 for _ in open(DST / "summary.csv", encoding="utf-8-sig")) - 1
    except OSError:
        return False


def load_detections():
    det = defaultdict(dict)
    if full_cache():
        with gzip.open(DST / "_detections.csv.gz", "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                det[r["video"]][int(r["frame"])] = (float(r["conf"]), [float(r[k]) for k in ("x1", "y1", "x2", "y2")])
        vids = {r["video"]: (float(r["fps"] or 0), int(r["n_frames"])) for r in csv.DictReader(open(DST / "_videos.csv", encoding="utf-8-sig"))}
    else:   # fallback: only the saved frames' scores (detected segments only, no miss candidates)
        for r in csv.DictReader(open(DST / "frames.csv", encoding="utf-8-sig")):
            if r["x1"]:
                det[r["video"]][int(r["frame"])] = (float(r["conf"]), [float(r[k]) for k in ("x1", "y1", "x2", "y2")])
        vids = {r["video"]: (float(r["fps"] or 0), int(r["n_frames"])) for r in csv.DictReader(open(DST / "summary.csv", encoding="utf-8-sig"))}
    return det, vids


# ------------------------------------------------------------------ build
def build():
    full = full_cache()
    det, vids = load_detections()
    if not full:
        print("all-frame scores not ready yet: building the detected segments only (run build again later for miss candidates)")
    saved = {r["video"]: [tuple(map(int, s.split("-"))) for s in r["segments"].split(";") if s]
             for r in csv.DictReader(open(DST / "summary.csv", encoding="utf-8-sig"))}
    items = []

    def item(kind, v, a, b, d):
        peak = max(range(a, b + 1), key=lambda i: d.get(i, (0, None))[0])
        c, box = d.get(peak, (0.0, None))
        items.append({"id": f"{v}#{a}-{b}", "kind": kind, "video": v, "seg": [a, b], "frame": peak, "peak": round(c, 3),
                      "boxes": [{"cls": "mounting", "xyxy": box, "state": "proposal"}] if box else []})

    for v in sorted(vids):
        d, n = det.get(v, {}), vids[v][1]
        acc = saved.get(v, [])
        for a, b in acc:
            item("detected", v, a, b, d)
        if not full:
            continue
        inside = {i for a, b in acc for i in range(a - GAP, b + GAP + 1)}
        cands = [(a, b) for a, b in runs([i for i, (c, _) in d.items() if c >= CAND and i not in inside])
                 if b - a + 1 >= 2 or max(d[i][0] for i in range(a, b + 1) if i in d) >= 0.2]
        for a, b in cands:
            item("candidate", v, a, b, d)
        if not acc and not cands:
            item("nohit", v, 0, max(n - 1, 0), d)
            if not items[-1]["boxes"]:
                items[-1]["frame"] = n // 2
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text(json.dumps({"task": "night video mounting review", "items": items}, ensure_ascii=False), encoding="utf-8")
    cnt = defaultdict(int)
    for it in items:
        cnt[it["kind"]] += 1
    print("wrote", REVIEW, dict(cnt))


# ------------------------------------------------------------------ apply
def apply():
    items = {it["id"]: it for it in json.loads(REVIEW.read_text(encoding="utf-8"))["items"]}
    lab = latest_labels()
    items.update({it["id"]: it for it in manual_items(lab)})
    det, vids = load_detections()
    want, decided = defaultdict(set), defaultdict(set)       # video -> frames that should / should not be saved
    rows = []
    for iid, r in lab.items():
        it = items.get(iid)
        if it is None or r["status"] != "confirmed":
            continue
        a, b = r.get("seg") or it["seg"]
        span = set(range(min(it["seg"][0], a), max(it["seg"][1], b) + 1))
        if it["kind"] != "manual":          # a removed manual segment says nothing about the detector's frames
            decided[it["video"]] |= span
        if r["mounting"]:
            want[it["video"]] |= set(range(a, b + 1))
        rows.append([it["video"], it["kind"], f"{it['seg'][0]}-{it['seg'][1]}", "승가" if r["mounting"] else "승가 아님",
                     f"{a}-{b}" if r["mounting"] else "", r.get("reviewer", ""), r.get("time", "")])
    moved = added = 0
    for v, span in decided.items():
        out = DST / Path(v).with_suffix(""); fp = DST / "_false_positive" / Path(v).with_suffix("")
        have = {int(p.stem[1:]) for p in out.glob("f*.jpg")} if out.exists() else set()
        for i in sorted((have & span) - want[v]):                       # saved but judged not mounting
            fp.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out / f"f{i:04d}.jpg"), str(fp / f"f{i:04d}.jpg")); moved += 1
        need = sorted(want[v] - have)
        if need:                                                        # mounting that was not saved (miss / longer span)
            out.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(SRC / v)); i = 0; need_s = set(need)
            while need_s:
                ok, im = cap.read()
                if not ok:
                    break
                if i in need_s:
                    back = fp / f"f{i:04d}.jpg"
                    if back.exists():
                        shutil.move(str(back), str(out / back.name))
                    else:
                        cv2.imwrite(str(out / f"f{i:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    need_s.discard(i); added += 1
                i += 1
    with open(DST / "_review" / "reviewed_segments.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "kind", "detected_seg", "decision", "mounting_seg", "reviewer", "time"])
        w.writerows(sorted(rows))
    print(f"applied {len(rows)} confirmed reviews: moved {moved} frames to _false_positive, added {added} frames")


# ------------------------------------------------------------------ GUI
def gui():
    from PySide6.QtCore import QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
    from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                                   QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSlider, QSplitter, QVBoxLayout,
                                   QWidget)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from canvas import Canvas

    class Timeline(QWidget):
        """detector confidence per frame; blue = segment under review, click to seek"""
        def __init__(self, seek):
            super().__init__()
            self.setFixedHeight(46); self.n, self.conf, self.seg, self.cur, self.seek = 1, {}, (0, 0), 0, seek
            self.manual, self.pending = [], None

        def mousePressEvent(self, e):
            self.seek(int(e.position().x() / max(self.width(), 1) * self.n))

        def mouseMoveEvent(self, e):
            self.mousePressEvent(e)

        def paintEvent(self, _):
            p = QPainter(self); W, Hh = self.width(), self.height(); bw = W / max(self.n, 1)
            p.fillRect(self.rect(), QColor(35, 38, 44))
            a, b = self.seg
            p.fillRect(QRectF(a * bw, 0, (b - a + 1) * bw, Hh), QColor(40, 80, 150))
            for i, c in self.conf.items():
                col = QColor(0, 220, 0) if c >= PEAK else QColor(230, 200, 0) if c >= LOW else QColor(140, 140, 140)
                p.fillRect(QRectF(i * bw, Hh - c * (Hh - 6), max(bw, 1), c * (Hh - 6)), col)
            for ma, mb in self.manual:
                p.fillRect(QRectF(ma * bw, 0, (mb - ma + 1) * bw, 9), QColor(230, 60, 220))
            if self.pending is not None:
                p.setPen(QPen(QColor(255, 140, 0), 3)); p.drawLine(int((self.pending + .5) * bw), 0, int((self.pending + .5) * bw), Hh)
            p.setPen(QPen(QColor(255, 255, 255), 2)); p.drawLine(int((self.cur + .5) * bw), 0, int((self.cur + .5) * bw), Hh)

    class Review(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("야간 승가 검토 - 오탐·미탐 확인"); self.resize(1500, 920)
            data = json.loads(REVIEW.read_text(encoding="utf-8"))
            self.items, self.saved = data["items"], latest_labels()
            self.items += manual_items(self.saved)
            self.mstart = None
            self.det, self.vids = load_detections()
            self.video, self.frames, self.visible = None, [], []
            self.seg, self.fi, self.box_frame = [0, 0], 0, None
            self.timer = QTimer(self); self.timer.timeout.connect(self._tick)
            self._build(); self._refill()

        # ---------- layout
        def _build(self):
            left = QWidget(); lv = QVBoxLayout(left)
            row = QHBoxLayout(); row.addWidget(QLabel("검토자")); self.reviewer = QLineEdit(getpass.getuser()); row.addWidget(self.reviewer); lv.addLayout(row)
            self.filter = QComboBox()
            self.filter.addItems(["검출됨 (오탐 확인)", "미탐 후보", "검출 없음 영상", "직접 추가한 미탐", "전체", "아직 검토 안 함", "승가로 판정", "승가 아님으로 판정", "모르겠음"])
            self.filter.currentIndexChanged.connect(self._refill); lv.addWidget(self.filter)
            self.listw = QListWidget(); self.listw.currentRowChanged.connect(self.show_current); lv.addWidget(self.listw, 1)
            self.count = QLabel(""); self.count.setWordWrap(True); lv.addWidget(self.count)

            mid = QWidget(); mv = QVBoxLayout(mid)
            self.canvas = Canvas(); self.canvas.changed.connect(self._drawn); mv.addWidget(self.canvas, 1)
            self.timeline = Timeline(self.seek); mv.addWidget(self.timeline)
            self.slider = QSlider(Qt.Horizontal); self.slider.valueChanged.connect(self.seek); mv.addWidget(self.slider)
            nav = QHBoxLayout()
            for text, fn in (("◀ 이전 프레임 (,)", lambda: self.seek(self.fi - 1)), ("▶ 재생/정지 (P)", self.play),
                             ("다음 프레임 (.) ▶", lambda: self.seek(self.fi + 1)), ("검토 구간 시작 ([)", lambda: self.set_seg(0)),
                             ("검토 구간 끝 (])", lambda: self.set_seg(1))):
                bt = QPushButton(text); bt.setFocusPolicy(Qt.NoFocus); bt.clicked.connect(fn); nav.addWidget(bt)
            mv.addLayout(nav)
            self.frame_info = QLabel(""); mv.addWidget(self.frame_info)

            right = QWidget(); rv = QVBoxLayout(right)
            self.info = QLabel(""); self.info.setWordWrap(True); rv.addWidget(self.info)
            for text, fn, color in (("✔ 승가 맞음 + 다음  (Enter)", lambda: self.save(True), "#2e7d32"),
                                    ("✘ 승가 아님 (오탐) + 다음  (X)", lambda: self.save(False), "#c62828"),
                                    ("? 모르겠음 + 다음  (U)", lambda: self.save(None), "#6d6d6d"),
                                    ("상자 지우기  (Delete)", self.canvas.delete_selected, ""),
                                    ("이전 항목  (PgUp)", lambda: self.step(-1), ""), ("다음 항목  (PgDn)", lambda: self.step(1), "")):
                bt = QPushButton(text); bt.setFocusPolicy(Qt.NoFocus); bt.setMinimumHeight(38); bt.clicked.connect(fn)
                if color:
                    bt.setStyleSheet(f"background:{color}; color:white; font-weight:bold")
                rv.addWidget(bt)
            box = QLabel("<b>놓친 승가 구간 추가</b> (이 동영상의 다른 위치)"); rv.addWidget(box)
            for text, fn, color in (("① 미탐 시작 = 현재 프레임  (S)", self.manual_start, "#e65100"),
                                    ("② 미탐 끝 = 현재 프레임 → 구간 추가  (E)", self.manual_end, "#8e24aa"),
                                    ("지정 취소  (Esc)", self.manual_cancel, "")):
                bt = QPushButton(text); bt.setFocusPolicy(Qt.NoFocus); bt.setMinimumHeight(34); bt.clicked.connect(fn)
                if color:
                    bt.setStyleSheet(f"background:{color}; color:white; font-weight:bold")
                rv.addWidget(bt)
            self.mstate = QLabel(""); self.mstate.setWordWrap(True); rv.addWidget(self.mstate)
            rv.addWidget(QLabel("메모")); self.note = QPlainTextEdit(); self.note.setMaximumHeight(80); rv.addWidget(self.note)
            hlp = QLabel("· 검출됨: 초록 점선 상자가 승가가 맞으면 ✔, 아니면 ✘\n"
                         "· 미탐 후보 / 검출 없음: 재생하거나 아래 막대를 눌러 훑어보고, 승가가 보이면 그 프레임에서 "
                         "소 두 마리를 드래그해 상자를 그린 뒤 ✔ (없으면 ✘)\n"
                         "· 승가가 이어지는 범위가 다르면 [ ] 로 구간 시작·끝을 고친 뒤 ✔\n"
                         "· 놓친 승가가 여러 프레임에 걸치면: 첫 프레임에서 ①(S) → 승가 장면에서 상자 드래그 → 마지막 프레임에서 ②(E). "
                         "추가한 구간은 막대 위 분홍색, 목록 '직접 추가한 미탐'에서 ✘ 로 지울 수 있음\n"
                         "· 막대: 검출 점수 (초록 ≥0.5, 노랑 ≥0.25, 회색 <0.25), 파란 배경 = 검토 구간")
            hlp.setWordWrap(True); hlp.setStyleSheet("color:#555"); rv.addWidget(hlp); rv.addStretch(1)

            sp = QSplitter()
            for w_, k in ((left, 0), (mid, 1), (right, 0)):
                sp.addWidget(w_); sp.setStretchFactor(sp.count() - 1, k)
            sp.setSizes([300, 950, 280]); self.setCentralWidget(sp)
            for key, fn in (("Return", lambda: self.save(True)), ("X", lambda: self.save(False)), ("U", lambda: self.save(None)),
                            ("Delete", self.canvas.delete_selected), (",", lambda: self.seek(self.fi - 1)), (".", lambda: self.seek(self.fi + 1)),
                            ("P", self.play), ("[", lambda: self.set_seg(0)), ("]", lambda: self.set_seg(1)),
                            ("PgUp", lambda: self.step(-1)), ("PgDown", lambda: self.step(1)),
                            ("S", self.manual_start), ("E", self.manual_end), ("Escape", self.manual_cancel)):
                QShortcut(QKeySequence(key), self, activated=fn)
            self.statusBar()

        # ---------- list
        def _decision(self, it):
            r = self.saved.get(it["id"])
            return None if r is None else ("?" if r["status"] == "uncertain" else ("Y" if r["mounting"] else "N"))

        def _keep(self, it):
            f, d = self.filter.currentText(), self._decision(it)
            return {"검출됨 (오탐 확인)": it["kind"] == "detected", "미탐 후보": it["kind"] == "candidate", "검출 없음 영상": it["kind"] == "nohit", "직접 추가한 미탐": it["kind"] == "manual",
                    "전체": True, "아직 검토 안 함": d is None, "승가로 판정": d == "Y", "승가 아님으로 판정": d == "N", "모르겠음": d == "?"}[f]

        def _refill(self):
            cur = self._cur()
            self.visible = [it for it in self.items if self._keep(it)]
            mark = {None: "·", "Y": "✔", "N": "✘", "?": "?"}
            self.listw.blockSignals(True); self.listw.clear()
            for it in self.visible:
                QListWidgetItem(f"{mark[self._decision(it)]} {it['video'].split(os.sep)[-1][:-10]}  {it['seg'][0]}-{it['seg'][1]}  ({it['peak']:.2f})", self.listw)
            self.listw.blockSignals(False)
            tot = defaultdict(lambda: [0, 0, 0])
            for it in self.items:
                d = self._decision(it); t = tot[it["kind"]]; t[0] += 1; t[1] += d is not None
                t[2] += (d == "N") if it["kind"] == "detected" else (d == "Y")
            nman = sum(self._decision(it) == "Y" for it in self.items if it["kind"] == "manual")
            self.count.setText(f"표시 {len(self.visible)}개\n"
                               f"검출됨 {tot['detected'][1]}/{tot['detected'][0]} 검토 · 오탐 {tot['detected'][2]}\n"
                               f"미탐 후보 {tot['candidate'][1]}/{tot['candidate'][0]} 검토 · 실제 승가 {tot['candidate'][2]}\n"
                               f"검출 없음 {tot['nohit'][1]}/{tot['nohit'][0]} 검토 · 놓친 승가 {tot['nohit'][2]}\n"
                               f"직접 추가한 미탐 구간 {nman}")
            if cur in self.visible:
                self.listw.setCurrentRow(self.visible.index(cur))
            elif self.visible:
                self.listw.setCurrentRow(0)

        def _cur(self):
            r = self.listw.currentRow()
            return self.visible[r] if 0 <= r < len(self.visible) else None

        def step(self, d):
            r = self.listw.currentRow() + d
            if 0 <= r < self.listw.count():
                self.listw.setCurrentRow(r)

        # ---------- video
        def _load_video(self, v):
            if v == self.video:
                return
            cap = cv2.VideoCapture(str(SRC / v)); self.frames = []
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                self.frames.append(im)
            self.video = v

        def show_current(self, *_):
            it = self._cur()
            if it is None:
                return
            self.timer.stop()
            self._load_video(it["video"])
            r = self.saved.get(it["id"])
            self.seg = list(r.get("seg") or it["seg"]) if r and r.get("seg") else list(it["seg"])
            self.user_boxes = {r["frame"]: r["boxes"]} if r and r.get("boxes") else {}
            self.note.setPlainText((r or {}).get("note", ""))
            n = len(self.frames)
            self.slider.blockSignals(True); self.slider.setRange(0, max(n - 1, 0)); self.slider.blockSignals(False)
            self.timeline.n = max(n, 1); self.timeline.conf = {i: c for i, (c, _) in self.det.get(it["video"], {}).items()}
            fps = self.vids.get(it["video"], (0, 0))[0]
            prior = "아직 검토 안 함" if r is None else f"{({'Y': '승가', 'N': '승가 아님', '?': '모르겠음'})[self._decision(it)]} · {r.get('reviewer', '')} · {r.get('time', '')}"
            self.info.setText(f"<b>{KIND_KO[it['kind']]}</b><br>{it['video']}<br>프레임 {n}개 · {fps:g} fps<br>"
                              f"검토 구간 {it['seg'][0]}-{it['seg'][1]} · 최고 점수 {it['peak']:.2f}<br>이전 판정: {prior}")
            if self.mstart and self.mstart[0] != it["video"]:
                self.mstart = None
            self._mstate()
            self.seek(r["frame"] if r and r.get("frame") is not None else it["frame"])

        def seek(self, i):
            if not self.frames:
                return
            i = max(0, min(int(i), len(self.frames) - 1)); self.fi = i
            self.slider.blockSignals(True); self.slider.setValue(i); self.slider.blockSignals(False)
            if i in self.user_boxes:
                boxes = self.user_boxes[i]
            else:
                c, bx = self.det.get(self.video, {}).get(i, (0.0, None))
                boxes = [{"cls": "mounting", "xyxy": bx, "state": "proposal"}] if bx and c >= CAND else []
            self.canvas.set_item(self.frames[i], boxes)
            self.timeline.seg, self.timeline.cur = tuple(self.seg), i
            self.timeline.manual = [tuple(x["seg"]) for x in self.items if x["kind"] == "manual" and x["video"] == self.video and self._decision(x) == "Y"]
            self.timeline.pending = self.mstart[1] if self.mstart and self.mstart[0] == self.video else None
            self.timeline.update()
            c = self.det.get(self.video, {}).get(i, (0.0, None))[0]
            fps = self.vids.get(self.video, (0, 0))[0] or 1
            self.frame_info.setText(f"프레임 {i} / {len(self.frames) - 1}  ({i / fps:.1f}초) · 검출 점수 {c:.2f} · "
                                    f"승가 구간 {self.seg[0]}-{self.seg[1]}" + ("  · 그린 상자 있음" if i in self.user_boxes else ""))

        def _drawn(self):
            self.user_boxes[self.fi] = [dict(b) for b in self.canvas.boxes]
            self.seek(self.fi)

        def play(self):
            if self.timer.isActive():
                self.timer.stop()
            else:
                self.timer.start(int(1000 / max(self.vids.get(self.video, (8, 0))[0] or 8, 1)))

        def _tick(self):
            self.seek(self.fi + 1 if self.fi + 1 < len(self.frames) else 0)

        # ---------- missed mounting added by hand
        def _mstate(self):
            if self.mstart and self.mstart[0] == self.video:
                self.mstate.setText(f"<span style='color:#e65100'>미탐 시작 프레임 {self.mstart[1]} 지정됨 → 승가 장면에서 상자를 그리고 "
                                    f"마지막 프레임으로 가서 ②(E)</span>")
            else:
                self.mstate.setText("")

        def manual_start(self):
            if not self.frames:
                return
            self.mstart = (self.video, self.fi); self._mstate(); self.seek(self.fi)

        def manual_cancel(self):
            self.mstart = None; self._mstate(); self.seek(self.fi)

        def manual_end(self):
            if not self.mstart or self.mstart[0] != self.video:
                QMessageBox.information(self, "미탐 구간", "먼저 놓친 승가가 시작되는 프레임에서 ①(S)을 누르세요."); return
            name = self.reviewer.text().strip()
            if not name:
                QMessageBox.information(self, "검토자", "검토자 이름을 먼저 입력하세요."); return
            a, b = sorted((self.mstart[1], self.fi))
            drawn = sorted(f for f, bx in self.user_boxes.items() if a <= f <= b and any(x.get("state") != "proposal" for x in bx))
            if not drawn:
                QMessageBox.information(self, "상자 필요", f"프레임 {a}~{b} 중 승가가 보이는 프레임에서 올라탄 소와 아래 소를 "
                                        "드래그해 상자를 그린 뒤 다시 ②(E)를 누르세요."); return
            f0 = drawn[-1]
            boxes = [dict(x, state="confirmed") for x in self.user_boxes[f0] if x.get("state") != "proposal"]
            stamp = dt.datetime.now().strftime("%H%M%S")
            it = {"id": f"{self.video}#manual-{a}-{b}-{stamp}", "kind": "manual", "video": self.video, "seg": [a, b],
                  "frame": f0, "peak": 0.0, "boxes": boxes}
            rec = {"id": it["id"], "status": "confirmed", "mounting": True, "seg": [a, b], "frame": f0, "boxes": boxes,
                   "reviewer": name, "time": dt.datetime.now().isoformat(timespec="seconds"), "note": "직접 추가한 미탐", "item": it}
            with open(labels_path(), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.saved[it["id"]] = rec; self.items.append(it)
            self.mstart = None; self._mstate()
            row = self.listw.currentRow(); self._refill(); self.listw.setCurrentRow(row) if row >= 0 else None
            self.seek(self.fi)
            self.statusBar().showMessage(f"미탐 구간 추가: {self.video} 프레임 {a}-{b} (상자는 프레임 {f0})")

        def set_seg(self, k):
            self.seg[k] = self.fi
            if self.seg[0] > self.seg[1]:
                self.seg = [self.seg[1], self.seg[0]] if k == 0 else [self.seg[1], self.seg[0]]
            self.seek(self.fi)

        # ---------- save
        def save(self, mounting):
            it = self._cur()
            if it is None:
                return
            name = self.reviewer.text().strip()
            if not name:
                QMessageBox.information(self, "검토자", "검토자 이름을 먼저 입력하세요."); return
            self.timer.stop()
            seg, frame, boxes = list(self.seg), self.fi, [dict(b, state="confirmed") for b in self.canvas.boxes]
            if mounting:
                drawn = [f for f, b in self.user_boxes.items() if b]
                if drawn and not boxes:
                    frame = drawn[-1]; boxes = [dict(b, state="confirmed") for b in self.user_boxes[frame]]
                if not boxes:
                    QMessageBox.information(self, "상자 필요", "승가가 보이는 프레임에서 소 두 마리를 드래그해 상자를 그린 뒤 다시 누르세요."); return
                if it["kind"] != "detected" and seg == it["seg"] and it["kind"] == "nohit":
                    seg = [max(0, frame - 2), min(len(self.frames) - 1, frame + 2)]   # whole video is not one mounting
                if not seg[0] <= frame <= seg[1]:
                    seg = [min(seg[0], frame), max(seg[1], frame)]
            if it["kind"] == "manual" and mounting and not self.canvas.boxes:
                boxes = it["boxes"]
            rec = {"id": it["id"], "status": "uncertain" if mounting is None else "confirmed", "mounting": bool(mounting),
                   "seg": seg if mounting else None, "frame": frame, "boxes": boxes if mounting else [],
                   "reviewer": name, "time": dt.datetime.now().isoformat(timespec="seconds"), "note": self.note.toPlainText().strip()}
            if it["kind"] == "manual":
                rec["item"] = it
            with open(labels_path(), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.saved[it["id"]] = rec
            row = self.listw.currentRow(); self._refill()
            self.statusBar().showMessage(f"저장: {it['id']} -> {'모르겠음' if mounting is None else '승가' if mounting else '승가 아님'}")
            if self.listw.count():
                self.listw.setCurrentRow(min(row + (1 if it in self.visible else 0), self.listw.count() - 1))

    app = QApplication.instance() or QApplication(sys.argv); app.setFont(QFont("맑은 고딕", 10))
    if not REVIEW.exists():
        QMessageBox.critical(None, "검토 목록 없음", f"{REVIEW} 가 없습니다. 먼저 'python video_mount_review.py build' 를 실행하세요.")
        return
    w = Review(); w.show(); sys.exit(app.exec())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "gui"
    {"build": build, "apply": apply, "gui": gui}[cmd]()
