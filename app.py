"""Gradio app: YOLOv8n (ONNX) object detection with hand-written NMS."""
import glob
import os
import time
import urllib.request

import cv2
import numpy as np
import gradio as gr

from src.coco_names import COCO80
from src.detector import YOLOv8ONNX, draw

MODEL = "yolov8n.onnx"
URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx"

if not os.path.exists(MODEL):
    print("Downloading yolov8n.onnx (12.8 MB) ...")
    urllib.request.urlretrieve(URL, MODEL)
det = YOLOv8ONNX(MODEL)


def run(img, conf):
    if img is None:
        raise gr.Error("Upload an image first.")
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    det.conf_thr = float(conf)
    t0 = time.time()
    boxes, cls, scores = det.detect(bgr)
    ms = (time.time() - t0) * 1000
    out = draw(bgr.copy(), boxes, cls, scores, COCO80)
    rows = [[COCO80[int(c)], round(float(s), 3), [int(v) for v in b]] for b, c, s in zip(boxes, cls, scores)]
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), rows, f"{len(rows)} detections in {ms:.0f} ms (CPU)"


with gr.Blocks(title="YOLOv8n ONNX detector") as demo:
    gr.Markdown("# YOLOv8n object detector (ONNX, hand-written letterbox + NMS)\nUpload an image or click an example.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(label="Input", type="numpy")
            conf = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Confidence threshold")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column():
            out = gr.Image(label="Detections")
            msg = gr.Textbox(label="Timing")
            tbl = gr.Dataframe(headers=["label", "confidence", "box [x1,y1,x2,y2]"], label="Objects")
    gr.Examples(sorted(glob.glob("assets/*.jpg")), inputs=inp)
    btn.click(run, [inp, conf], [out, tbl, msg])

if __name__ == "__main__":
    demo.launch()
