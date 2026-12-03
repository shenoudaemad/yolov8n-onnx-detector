"""Run YOLOv8n (ONNX) over assets/, write annotated images + a JSON report."""
import glob
import json
import os
import time

import cv2

from src.coco_names import COCO80
from src.detector import YOLOv8ONNX, draw

os.makedirs("results", exist_ok=True)
det = YOLOv8ONNX("yolov8n.onnx")
report = {}
for path in sorted(glob.glob("assets/*.jpg")):
    img = cv2.imread(path)
    t0 = time.time()
    boxes, cls, conf = det.detect(img)
    ms = (time.time() - t0) * 1000
    name = os.path.basename(path)
    out = draw(img.copy(), boxes, cls, conf, COCO80)
    cv2.imwrite(f"results/{name}", out)
    dets = [{"label": COCO80[int(c)], "conf": round(float(s), 3),
             "box": [round(float(v), 1) for v in b]} for b, c, s in zip(boxes, cls, conf)]
    report[name] = {"inference_ms": round(ms, 1), "n_detections": len(dets), "detections": dets}
    print(f"{name}: {len(dets)} detections in {ms:.0f}ms -> " +
          ", ".join(f"{d['label']} {d['conf']}" for d in dets[:8]))
with open("results/detections.json", "w") as f:
    json.dump(report, f, indent=2)
