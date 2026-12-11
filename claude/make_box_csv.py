"""Mounting box per image in night_files_claude_mounting (sure: folder root, unsure: _애매).
Box = the mounting detector's best box on that frame; frames inside a segment where the detector gave no box
get a box linearly interpolated from the nearest detected frames before/after (box_source = interpolated)."""
import csv, gzip, os
from collections import defaultdict
from pathlib import Path
from PIL import Image
import pandas as pd

O = Path(r"E:\Video\night_files_claude_mounting")
det = defaultdict(dict)
with gzip.open(r"E:\Video\night_files_mounting_frames\_detections.csv.gz", "rt", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        det[r["video"]][int(r["frame"])] = (float(r["conf"]), [float(r[k]) for k in ("x1", "y1", "x2", "y2")])
seg = pd.read_csv(O / "_claude_segments.csv")
seg = seg[seg.claude_mounting == 1]
HDR = ["file", "video", "frame", "certainty", "x1", "y1", "x2", "y2", "img_w", "img_h", "cx_norm", "cy_norm", "w_norm", "h_norm",
       "conf", "box_source"]
out = {"확신": [], "애매": []}
stats = defaultdict(int)
for r in seg.itertuples():
    a, b = map(int, r.segment.split("-")); d = det[r.video]
    pre = "_".join(Path(r.video).with_suffix("").parts)
    folder = O if r.certainty == "확신" else O / "_애매"
    have = sorted(k for k in d if a <= k <= b)
    for k in range(a, b + 1):
        fn = f"{pre}_f{k:04d}.jpg"; p = folder / fn
        if not p.exists():
            stats["missing_image"] += 1; continue
        if k in d:
            conf, box = d[k]; src = "detector"
        else:
            prev = [x for x in have if x < k]; nxt = [x for x in have if x > k]
            if prev and nxt:
                p0, p1 = prev[-1], nxt[0]; t = (k - p0) / (p1 - p0)
                box = [d[p0][1][i] * (1 - t) + d[p1][1][i] * t for i in range(4)]; src = "interpolated"
            elif prev or nxt:
                box = d[(prev or nxt)[-1 if prev else 0]][1]; src = "nearest"
            else:
                box = None; src = "none"
            conf = ""
        stats[src] += 1
        w, h = Image.open(p).size
        row = [fn if r.certainty == "확신" else f"_애매/{fn}", r.video, k, r.certainty]
        if box:
            x1, y1, x2, y2 = [max(0.0, v) for v in box]; x2, y2 = min(x2, w), min(y2, h)
            row += [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), w, h,
                    round((x1 + x2) / 2 / w, 5), round((y1 + y2) / 2 / h, 5), round((x2 - x1) / w, 5), round((y2 - y1) / h, 5)]
        else:
            row += ["", "", "", "", w, h, "", "", "", ""]
        row += [conf, src]
        out[r.certainty].append(row)
for cert, rows in out.items():
    target = (O if cert == "확신" else O / "_애매") / "boxes.csv"
    with open(target, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.writer(f); w_.writerow(HDR); w_.writerows(rows)
    print(target, len(rows))
with open(O / "boxes_all.csv", "w", newline="", encoding="utf-8-sig") as f:
    w_ = csv.writer(f); w_.writerow(HDR); w_.writerows(out["확신"] + out["애매"])
print(dict(stats))
