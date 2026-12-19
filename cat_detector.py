"""Local cat detector: YOLOX-Nano (COCO, Apache-2.0) on onnxruntime.

Runs on the Pi so the cloud model never needs the photo to know where the cat
is: we send it the cat's position as text next to the depth image.

YOLOX-Nano is ~0.9M parameters, 416x416 input, one ONNX file of about 3.6 MB.
Get it from the official YOLOX release (see README).
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

COCO_CAT = 15
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def center_x(self):
        return (self.x1 + self.x2) / 2

    def area_fraction(self, frame_w, frame_h):
        return (self.x2 - self.x1) * (self.y2 - self.y1) / (frame_w * frame_h)


def letterbox(rgb, size):
    """YOLOX preprocessing: BGR, keep aspect ratio, pad with 114, no normalisation.
    Returns (1x3xSxS float32, scale)."""
    h, w = rgb.shape[:2]
    scale = min(size / h, size / w)
    resized = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                         (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    padded = np.full((size, size, 3), 114, dtype=np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), scale


def decode(raw, size, class_id, score_threshold):
    """YOLOX raw head output (N x 85: cx, cy, w, h, obj, 80 class scores, grid-relative)
    -> boxes (x1, y1, x2, y2) in input pixels and scores, for one class."""
    grids, strides = [], []
    for stride in STRIDES:
        n = size // stride
        ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xs, ys), -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    grids = np.concatenate(grids).astype(np.float32)
    strides = np.concatenate(strides).astype(np.float32)

    xy = (raw[:, :2] + grids) * strides
    wh = np.exp(raw[:, 2:4]) * strides
    scores = raw[:, 4] * raw[:, 5 + class_id]
    keep = scores >= score_threshold
    xy, wh, scores = xy[keep], wh[keep], scores[keep]
    boxes = np.concatenate((xy - wh / 2, xy + wh / 2), axis=1)
    return boxes, scores


def nms(boxes, scores, iou_threshold=0.45):
    order = scores.argsort()[::-1]
    kept = []
    while order.size:
        i = order[0]
        kept.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][iou < iou_threshold]
    return kept


class CatDetector:
    def __init__(self, model="models/yolox_nano.onnx", input_size=416,
                 score_threshold=0.35, threads=4):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            model, sess_options=opts, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self.input_size = input_size
        self.score_threshold = score_threshold

    def detect(self, rgb):
        """Cats in an RGB frame, best first, in frame pixel coordinates."""
        x, scale = letterbox(rgb, self.input_size)
        raw = self._session.run(None, {self._input_name: x})[0][0]
        boxes, scores = decode(raw, self.input_size, COCO_CAT, self.score_threshold)
        h, w = rgb.shape[:2]
        found = []
        for i in nms(boxes, scores):
            x1, y1, x2, y2 = np.clip(boxes[i] / scale, 0, [w, h, w, h])
            found.append(Detection(float(x1), float(y1), float(x2), float(y2), float(scores[i])))
        return found


def bearing_deg(u, frame_w, hfov_deg):
    """Horizontal angle to pixel column u, + = right of centre.

    Pinhole approximation from the lens's horizontal field of view. The wide
    lens is a fisheye, so this is off by several degrees near the edges until
    the camera is calibrated (docs/architecture-v2.md, Layer 2).
    """
    fx = (frame_w / 2) / math.tan(math.radians(hfov_deg / 2))
    return math.degrees(math.atan2(u - frame_w / 2, fx))


def describe_cat(detections, frame_w, frame_h, hfov_deg, depth01=None):
    """One line of text for the planner, e.g.
    'Cat detector: cat 12° to the right, fills 18% of the view, nearness 0.81 (1 = nearest thing in view), confidence 0.77.'
    `depth01` is the normalised depth map (1 = nearest), same size as the frame."""
    if not detections:
        return "Cat detector: no cat in view."
    d = detections[0]
    bearing = bearing_deg(d.center_x, frame_w, hfov_deg)
    side = "straight ahead" if abs(bearing) < 3 else f"{abs(bearing):.0f}° to the {'right' if bearing > 0 else 'left'}"
    parts = [f"cat {side}", f"fills {d.area_fraction(frame_w, frame_h) * 100:.0f}% of the view"]
    if depth01 is not None:
        box = depth01[int(d.y1):int(math.ceil(d.y2)), int(d.x1):int(math.ceil(d.x2))]
        if box.size:
            parts.append(f"nearness {float(np.median(box)):.2f} (1 = nearest thing in view)")
    parts.append(f"confidence {d.score:.2f}")
    extra = f" {len(detections) - 1} more cat(s) also seen." if len(detections) > 1 else ""
    return "Cat detector: " + ", ".join(parts) + "." + extra
