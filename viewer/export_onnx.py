"""Export the YOLOv8n mounting detector (MOUNT_MODEL, *.pt) to viewer/mounting_model.onnx for the box viewer.

Input size 640x480 (w x h): the night frames are 480x360 (4:3), so this matches what ultralytics uses for a .pt model
(rectangular letterbox), and the viewer's boxes agree with the .pt model.
usage: python export_onnx.py   (needs ultralytics, onnx)
"""
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

src = Path(os.environ.get("MOUNT_MODEL", "mounting_yolov8n.pt"))
out = YOLO(str(src)).export(format="onnx", imgsz=[480, 640], opset=12, simplify=False, device="cpu")
dst = Path(__file__).resolve().parent / "mounting_model.onnx"
shutil.move(out, dst)
print(dst)
