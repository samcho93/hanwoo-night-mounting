"""Re-detect mounting boxes with the mounting detector (MOUNT_MODEL) for images in night_files_claude_mounting that are
not labelled yet (no 'reviewed' value in boxes.csv and no record in boxes_edits.jsonl). Labelled images are untouched.

Box rule (same idea as the first box CSV): all boxes with conf >= 0.25; if none, the best box with conf >= 0.05;
if none, a box interpolated from the nearest detected frames of the same video in the same folder (interpolated)
or copied from the nearest one (nearest); otherwise no box (none). box_source = detector_v2 / detector_v2_low / ...

Writes: boxes.csv and boxes_original.csv of both folders (boxes_original.csv is the viewer's baseline for 'ok'/'edit')
and the root boxes_all.csv. Every CSV is first copied to <root>\\_backup_before_redetect_<time>\\.
usage: redetect_unlabeled.py [--dry]
"""
import csv, datetime as dt, hashlib, json, os, shutil, sys
from collections import defaultdict
from pathlib import Path
from ultralytics import YOLO

O = Path(r"E:\Video\night_files_claude_mounting")          # folder with boxes.csv and _애매\boxes.csv
MODEL = Path(os.environ.get("MOUNT_MODEL", "mounting_yolov8n.pt"))   # YOLOv8n mounting detector weights (not in this repo)
U = "_애매"
HI, LO = 0.25, 0.05
NORM = ("cx_norm", "cy_norm", "w_norm", "h_norm")


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f); return r.fieldnames, list(r)


def write(p, fields, rows):
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    tmp.replace(p)


def main(dry=False):
    folders = [(O, ""), (O / U, U + "/")]
    targets, meta = set(), {}
    for folder, pre in folders:
        _, rows = read(folder / "boxes.csv")
        edited = set()
        if (folder / "boxes_edits.jsonl").exists():
            edited = {pre + json.loads(l)["file"] for l in open(folder / "boxes_edits.jsonl", encoding="utf-8") if l.strip()}
        rev = {r["file"] for r in rows if r.get("reviewed")}
        for r in rows:
            k = r["file"].replace("\\", "/")
            if k not in rev and k not in edited and k not in meta:
                meta[k] = r; targets.add(k)
    print("unlabelled images", len(targets), flush=True)
    if dry:
        return
    model = YOLO(str(MODEL))
    keys = sorted(targets)
    det = {}
    for i in range(0, len(keys), 64):
        batch = keys[i:i + 64]
        for k, res in zip(batch, model.predict([str(O / k) for k in batch], conf=LO, imgsz=640, verbose=False, device=0)):
            b = res.boxes
            det[k] = sorted(((float(c), [float(v) for v in xy]) for c, xy in zip(b.conf.tolist(), b.xyxy.tolist())), reverse=True)
        if i % 3200 == 0:
            print(f"detected {i + len(batch)}/{len(keys)}", flush=True)
    # per (folder, video): detected frames for interpolation
    by_vid = defaultdict(dict)
    for k, d in det.items():
        if d:
            m = meta[k]; by_vid[(k.startswith(U + "/"), m["video"])][int(m["frame"])] = d[0][1]
    new_rows, stats = {}, defaultdict(int)
    for k in keys:
        m, d = meta[k], det[k]
        W, Hh = float(m["img_w"]), float(m["img_h"])
        hi = [x for x in d if x[0] >= HI]
        if hi:
            boxes, src = hi, "detector_v2"
        elif d:
            boxes, src = d[:1], "detector_v2_low"
        else:
            have = by_vid[(k.startswith(U + "/"), m["video"])]; f = int(m["frame"])
            prev = [x for x in have if x < f]; nxt = [x for x in have if x > f]
            if prev and nxt:
                p0, p1 = max(prev), min(nxt); t = (f - p0) / (p1 - p0)
                boxes, src = [("", [have[p0][j] * (1 - t) + have[p1][j] * t for j in range(4)])], "interpolated_v2"
            elif prev or nxt:
                boxes, src = [("", have[max(prev) if prev else min(nxt)])], "nearest_v2"
            else:
                boxes, src = [], "none_v2"
        stats[src] += 1
        out = []
        for c, b in boxes:
            x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(W, b[2]), min(Hh, b[3])
            r = dict(m); r.update(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1),
                                 cx_norm=round((x1 + x2) / 2 / W, 5), cy_norm=round((y1 + y2) / 2 / Hh, 5),
                                 w_norm=round((x2 - x1) / W, 5), h_norm=round((y2 - y1) / Hh, 5),
                                 conf=round(c, 3) if c != "" else "", box_source=src, reviewed="")
            out.append(r)
        if not out:
            r = dict(m)
            for c in ("x1", "y1", "x2", "y2", "conf") + NORM:
                r[c] = ""
            r.update(box_source=src, reviewed=""); out.append(r)
        new_rows[k] = out
    print(json.dumps(dict(stats)), flush=True)
    bak = O / f"_backup_before_redetect_{dt.datetime.now():%Y%m%d_%H%M%S}"
    files = [O / "boxes.csv", O / "boxes_original.csv", O / "boxes_all.csv", O / U / "boxes.csv", O / U / "boxes_original.csv"]
    for p in files:
        if p.exists():
            dst = bak / p.relative_to(O); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
    for p in files:
        if not p.exists():
            continue
        fields, rows = read(p)
        if "reviewed" not in fields:
            fields = fields + ["reviewed"]
        out, done, n = [], set(), 0
        for r in rows:
            k = r["file"].replace("\\", "/")
            if k in new_rows:
                if k not in done:
                    out.extend(new_rows[k]); done.add(k); n += 1
            else:
                out.append(r)
        write(p, fields, out)
        print(p.relative_to(O), "images replaced", n, "rows", len(out), flush=True)
    (bak / "README.txt").write_text(
        f"CSV files before redetect_unlabeled.py ({dt.datetime.now():%Y-%m-%d %H:%M}).\n"
        f"Model: {MODEL.name} sha256 {hashlib.sha256(MODEL.read_bytes()).hexdigest()[:16]}\n"
        f"Re-detected unlabelled images: {len(keys)}\n{json.dumps(dict(stats))}\n", encoding="utf-8")
    print("backup", bak)


if __name__ == "__main__":
    main("--dry" in sys.argv)
