"""Save frames where mounting occurs in the night videos (SRC folder; images are ignored).
Detector: paper's YOLOv8n mounting detector. A frame is kept when it lies in a segment of
frames with conf>=0.25 (gaps of <=2 frames merged), segment length>=3 and peak conf>=0.5."""
import csv, glob, os, sys, time
import cv2
from ultralytics import YOLO
SRC = r"E:\Video\night_files"; DST = r"E:\Video\night_files_mounting_frames"
LOW, PEAK, MINLEN, GAP = 0.25, 0.5, 3, 2
m = YOLO(os.environ.get("MOUNT_MODEL", "mounting_yolov8n.pt"))   # YOLOv8n mounting detector weights (not in this repo)
vids = sorted(glob.glob(os.path.join(SRC, "*", "*", "*_video.mp4")))
os.makedirs(DST, exist_ok=True)
summ_path = os.path.join(DST, "summary.csv"); det_path = os.path.join(DST, "frames.csv")
done = set()
if os.path.exists(summ_path):
    done = {r["video"] for r in csv.DictReader(open(summ_path, encoding="utf-8-sig"))}
new = not os.path.exists(summ_path)
fs = open(summ_path, "a", newline="", encoding="utf-8-sig"); fd = open(det_path, "a", newline="", encoding="utf-8-sig")
ws, wd = csv.writer(fs), csv.writer(fd)
if new:
    ws.writerow(["video", "fps", "n_frames", "n_saved", "segments", "peak_conf"])
    wd.writerow(["video", "frame", "time_s", "saved_as", "conf", "x1", "y1", "x2", "y2"])
t0 = time.time(); tot = 0
for k, v in enumerate(vids):
    rel = os.path.relpath(v, SRC)
    if rel in done: continue
    cap = cv2.VideoCapture(v); fps = cap.get(cv2.CAP_PROP_FPS) or 0; frames = []
    while True:
        ok, im = cap.read()
        if not ok: break
        frames.append(im)
    best = []
    for i in range(0, len(frames), 32):
        for r in m.predict(frames[i:i + 32], conf=0.10, imgsz=640, device=0, verbose=False):
            if len(r.boxes):
                j = int(r.boxes.conf.argmax()); best.append((float(r.boxes.conf[j]), r.boxes.xyxy[j].tolist()))
            else:
                best.append((0.0, None))
    hit = [c >= LOW for c, _ in best]
    segs, s, last = [], None, None
    for i, h in enumerate(hit):
        if h:
            if s is None: s = i
            elif i - last > GAP + 1: segs.append((s, last)); s = i
            last = i
    if s is not None: segs.append((s, last))
    segs = [(a, b) for a, b in segs if b - a + 1 >= MINLEN and max(best[i][0] for i in range(a, b + 1)) >= PEAK]
    out = os.path.join(DST, os.path.splitext(rel)[0]); n = 0
    for a, b in segs:
        os.makedirs(out, exist_ok=True)
        for i in range(a, b + 1):
            name = f"f{i:04d}.jpg"; cv2.imwrite(os.path.join(out, name), frames[i], [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
            c, bx = best[i]
            wd.writerow([rel, i, round(i / fps, 2) if fps else "", os.path.join(os.path.splitext(rel)[0], name), round(c, 3)] + ([round(x, 1) for x in bx] if bx else ["", "", "", ""]))
    ws.writerow([rel, fps, len(frames), n, ";".join(f"{a}-{b}" for a, b in segs), round(max([c for c, _ in best] or [0]), 3)])
    fs.flush(); fd.flush(); tot += n
    if k % 100 == 0: print(f"{k}/{len(vids)} saved {tot} frames, {time.time()-t0:.0f}s", flush=True)
print("done", len(vids), "videos, saved", tot, "frames", f"{time.time()-t0:.0f}s")
