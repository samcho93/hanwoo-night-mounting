"""Per-frame mounting detections for every night video (cache for video_mount_review.py).
Writes <DST>/_detections.csv.gz: video, frame, conf, x1, y1, x2, y2 (best box per frame, conf>=0.05; 0 rows omitted)
and <DST>/_videos.csv: video, fps, n_frames."""
import csv, glob, gzip, os, sys, time
import cv2
from ultralytics import YOLO
SRC = r"E:\Video\night_files"; DST = r"E:\Video\night_files_mounting_frames"
m = YOLO(os.environ.get("MOUNT_MODEL", "mounting_yolov8n.pt"))   # YOLOv8n mounting detector weights (not in this repo)
vids = sorted(glob.glob(os.path.join(SRC, "*", "*", "*_video.mp4")))
fd = gzip.open(os.path.join(DST, "_detections.csv.gz"), "wt", newline="", encoding="utf-8"); wd = csv.writer(fd)
fv = open(os.path.join(DST, "_videos.csv"), "w", newline="", encoding="utf-8-sig"); wv = csv.writer(fv)
wd.writerow(["video", "frame", "conf", "x1", "y1", "x2", "y2"]); wv.writerow(["video", "fps", "n_frames"])
t0 = time.time()
for k, v in enumerate(vids):
    rel = os.path.relpath(v, SRC); cap = cv2.VideoCapture(v); fps = cap.get(cv2.CAP_PROP_FPS) or 0; frames = []
    while True:
        ok, im = cap.read()
        if not ok: break
        frames.append(im)
    i0 = 0
    for i in range(0, len(frames), 32):
        for j, r in enumerate(m.predict(frames[i:i + 32], conf=0.05, imgsz=640, device=0, verbose=False)):
            if len(r.boxes):
                b = int(r.boxes.conf.argmax())
                wd.writerow([rel, i + j, round(float(r.boxes.conf[b]), 3)] + [round(x, 1) for x in r.boxes.xyxy[b].tolist()])
    wv.writerow([rel, fps, len(frames)])
    if k % 200 == 0: print(f"{k}/{len(vids)} {time.time()-t0:.0f}s", flush=True)
fd.close(); fv.close(); print("done", time.time() - t0)
