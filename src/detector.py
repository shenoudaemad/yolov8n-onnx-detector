"""YOLOv8 ONNX inference with hand-written pre/post-processing (no ultralytics)."""
import cv2
import numpy as np
import onnxruntime as ort


def letterbox(img, size=640):
    """Resize keeping aspect ratio, pad to square. Returns (canvas, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def iou(box, boxes):
    """IoU of one box [x1,y1,x2,y2] against an (N,4) array."""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.45):
    """Class-agnostic-free NMS written from scratch. Returns kept indices."""
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) < iou_thr]
    return np.array(keep)


class YOLOv8ONNX:
    def __init__(self, model_path, conf_thr=0.35):
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.conf_thr = conf_thr

    def detect(self, img_bgr):
        canvas, scale, pad_x, pad_y = letterbox(img_bgr)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]  # (84, 8400)
        boxes_cx_cy, scores_all = out[:4].T, out[4:].T  # (8400,4), (8400,80)
        cls = scores_all.argmax(axis=1)
        conf = scores_all.max(axis=1)
        m = conf > self.conf_thr
        if not m.any():
            return np.empty((0, 4)), np.empty(0, int), np.empty(0)
        cx, cy, w, h = boxes_cx_cy[m].T
        x1 = (cx - w / 2 - pad_x) / scale; y1 = (cy - h / 2 - pad_y) / scale
        x2 = (cx + w / 2 - pad_x) / scale; y2 = (cy + h / 2 - pad_y) / scale
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        H, W = img_bgr.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
        cls, conf = cls[m], conf[m]
        keep_all = []
        for c in np.unique(cls):  # per-class NMS
            idx = np.where(cls == c)[0]
            keep_all.extend(idx[nms(boxes[idx], conf[idx])])
        keep_all = np.array(sorted(keep_all))
        return boxes[keep_all], cls[keep_all], conf[keep_all]


def draw(img, boxes, cls, conf, names):
    palette = {}
    for b, c, s in zip(boxes, cls, conf):
        palette.setdefault(int(c), tuple(int(v) for v in np.random.default_rng(int(c)).integers(50, 255, 3)))
        color = palette[int(c)]
        x1, y1, x2, y2 = (int(v) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{names[int(c)]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img
