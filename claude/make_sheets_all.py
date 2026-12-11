"""Blind contact sheets for Claude's own review: each human-reviewed segment -> 3 representative frames
(cropped around the detector box), rows numbered in shuffled order. The id<->number key goes to a separate file."""
import csv, gzip, json, os, random, sys
from collections import defaultdict
import cv2, numpy as np

R = r"E:\Video\night_files_mounting_frames\_review"; SRC = r"E:\Video\night_files"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
items = {it["id"]: it for it in json.load(open(os.path.join(R, "review.json"), encoding="utf-8"))["items"]}
lab = {}
for l in open(os.path.join(R, "review.labels.jsonl"), encoding="utf-8"):
    r = json.loads(l); lab[r["id"]] = r
done = {v["id"] for v in json.load(open(sys.argv[2], encoding="utf-8")).values()}
ids = [i for i, it in items.items() if it["kind"] == "detected" and i not in done]
ids.sort()
det = defaultdict(dict)
with gzip.open(r"E:\Video\night_files_mounting_frames\_detections.csv.gz", "rt", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        det[r["video"]][int(r["frame"])] = (float(r["conf"]), [float(r[k]) for k in ("x1", "y1", "x2", "y2")])


def pick(a, b, peak):
    n = b - a + 1
    if n <= 3:
        return list(range(a, b + 1))
    c = {peak, a + n // 4, b - n // 4}
    for f in range(a, b + 1):          # fill up to 3 distinct frames
        if len(c) >= 3:
            break
        c.add(f)
    return sorted(c)


def crop(im, box, hh=300):
    x1, y1, x2, y2 = box; m = 0.5 * max(x2 - x1, y2 - y1); H, W = im.shape[:2]
    c = im[int(max(0, y1 - m)):int(min(H, y2 + m)), int(max(0, x1 - m)):int(min(W, x2 + m))]
    return cv2.resize(c, (int(c.shape[1] * hh / c.shape[0]), hh))


key, rows = {}, []
for n, i in enumerate(ids, 1):
    it = items[i]; a, b = it["seg"]; fr = pick(a, b, it["frame"]); d = det[it["video"]]
    peak_box = it["boxes"][0]["xyxy"] if it["boxes"] else None
    cap = cv2.VideoCapture(os.path.join(SRC, it["video"])); frames = {}; k = 0
    while k <= max(fr):
        ok, im = cap.read()
        if not ok: break
        if k in fr: frames[k] = im
        k += 1
    tiles = []
    for f in fr:
        bx = d.get(f, (0, None))[1] or peak_box
        t = crop(frames[f], bx); tiles.append(t)
    row = np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles])
    row = cv2.copyMakeBorder(row, 34, 6, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(row, f"#{n}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    rows.append(row); key[n] = {"id": i, "frames": fr}
PER = 6
for s in range(0, len(rows), PER):
    grp = rows[s:s + PER]; W = max(r.shape[1] for r in grp)
    sheet = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for r in grp])
    cv2.imwrite(os.path.join(OUT, f"sheet_{s // PER + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
json.dump(key, open(os.path.join(OUT, "_key.json"), "w", encoding="utf-8"), ensure_ascii=False)
print(len(rows), "segments,", (len(rows) + PER - 1) // PER, "sheets")
