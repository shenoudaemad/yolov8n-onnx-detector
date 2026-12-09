# YOLOv8n · كشف أجسام من غير ultralytics

<div dir="rtl">

**كشف أجسام بموديل YOLOv8n، وكل حاجة حواليه مكتوبة بالإيد: letterbox، وفك مخرجات الشبكة، وNMS لكل فئة.**

![YOLOv8n · كشف أجسام من غير ultralytics](results/000000000139.jpg)

- **7 أجسام** في صورة غرفة معيشة بثقة 0.93 للتلفزيون، و**0.96** للدب في صورة تانية، بزمن استدلال **82–92 مللي ثانية** على المعالج.
- 8,400 مرساة × 80 فئة اتفكّوا يدوياً، وNMS مكتوب من الصفر لكل فئة.
- كل الصناديق والدرجات محفوظة في `results/detections.json`.

## جرّبه في 30 ثانية

```bash
git clone https://github.com/shenoudaemad/yolov8n-onnx-detector
cd yolov8n-onnx-detector
./run_app.sh
```

على ويندوز: `run_app.bat`. الأمر بيعمل بيئة بايثون، ويسطّب المطلوب، ويشغّل التطبيق، وتفتح الرابط اللي بيطبعه. من غير أي مفتاح ولا حساب.

## الحدود

الموديل نفسه مدرَّب من برّه (YOLOv8n من Ultralytics)؛ المشروع بيغطي المعالجة قبل وبعد الشبكة بس. ودقة الأجسام الصغيرة على المعالج مش مضمونة.

الصور الباقية (results/000000000139.jpg` و `results/000000000285.jpg) والنتايج الكاملة في `results/`.

</div>

---

# YOLOv8n ONNX Object Detector (no ultralytics) (English)

Real-time object detection with a pretrained YOLOv8n ONNX model, where
everything except the ONNX runtime is hand-written: letterbox preprocessing,
output decoding (8,400 anchors x 80 COCO classes), per-class non-maximum
suppression from scratch, and OpenCV visualization.

## Results (COCO val2017 samples, CPU)

| Image | Detections | Inference |
|---|---|---|
| 000000000139.jpg | 7 (tv 0.93, chair 0.85, person 0.71, ...) | 92 ms |
| 000000000285.jpg | 1 (bear 0.96) | 88 ms |
| 000000000632.jpg | 5 (bed 0.91, potted plant 0.88, ...) | 83 ms |
| 000000000724.jpg | 2 (stop sign 0.97, stop sign 0.41) | 82 ms |

![living room](results/000000000139.jpg)
![bear](results/000000000285.jpg)

All boxes and scores in [results/detections.json](results/detections.json).

## Run the app (ready to use)

Upload an image (or click an example) and see detected objects with boxes, confidences and timing. The 12.8 MB model downloads automatically on first launch.

```bash
git clone https://github.com/shenoudaemad/yolov8n-onnx-detector
cd yolov8n-onnx-detector
./run_app.sh          # Windows: double-click run_app.bat
```

That creates a virtualenv, installs the requirements and starts the app. Open the printed
address (usually http://127.0.0.1:7860) in your browser. Or do it by hand:

```bash
pip install -r requirements.txt
python app.py
```

Needs Python 3.9+. The app is a [Gradio](https://gradio.app) UI in [`app.py`](app.py).

## Usage

```bash
pip install -r requirements.txt
# download the model (12.8 MB) and try your own images in assets/
curl -L -o yolov8n.onnx https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx
python detect.py   # annotates assets/*.jpg into results/
```

## Layout

- `src/detector.py` — letterbox, IoU, hand-written per-class NMS, ONNX session wrapper, drawing
- `src/coco_names.py` — the 80 COCO class names
- `detect.py` — batch demo over `assets/`, JSON report into `results/`

Model: YOLOv8n by Ultralytics (AGPL-3.0), downloaded separately; this repo is
the inference pipeline around it.

## License

MIT — see [LICENSE](LICENSE).
