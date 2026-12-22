"""Local depth estimation with Depth Anything V2.

Runs on the Pi so that a depth image, not the camera photo, is what leaves the
robot. Depth Anything V2 gives *relative* inverse depth: bigger values are
nearer, but the numbers aren't in centimetres and their scale changes from
frame to frame. Good for "what's near, what's far, what shape is it"; not good
enough to decide when to stop. The ultrasonic sensor stays the hard stop.

Two backends, same pre/post-processing:
  - "onnx": onnxruntime + a .onnx export of the model. Lighter install and
    faster on the Pi's CPU. Recommended.
  - "torch": PyTorch + Hugging Face transformers. Downloads weights by model id
    on first run. Easiest to get going, heavier and slower.

Model licences: Depth-Anything-V2-Small is Apache-2.0. Base and Large are
CC-BY-NC-4.0 (non-commercial).
"""

import base64

import cv2
import numpy as np

DEFAULT_TORCH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

# Depth Anything's ViT backbone works on 14-pixel patches
PATCH = 14
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_input_shape(frame_h, frame_w, input_width):
    """(height, width) to feed the model: `input_width` wide, frame's aspect ratio,
    both sides rounded to a multiple of 14."""
    w = max(PATCH, round(input_width / PATCH) * PATCH)
    h = max(PATCH, round(input_width * frame_h / frame_w / PATCH) * PATCH)
    return h, w


def preprocess(rgb, input_width):
    """RGB uint8 HxWx3 -> float32 1x3xhxw, ImageNet-normalised."""
    h, w = model_input_shape(rgb.shape[0], rgb.shape[1], input_width)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class DepthEstimator:
    """Turns an RGB frame into a relative depth map (float32, same HxW as the frame,
    bigger = nearer)."""

    def __init__(self, backend="onnx", model="models/depth_anything_v2_small.onnx",
                 input_width=308, threads=4):
        self.input_width = input_width
        self.backend = backend
        if backend == "onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self._session = ort.InferenceSession(
                model, sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
        elif backend == "torch":
            import torch
            from transformers import AutoModelForDepthEstimation
            torch.set_num_threads(threads)
            self._torch = torch
            self._model = AutoModelForDepthEstimation.from_pretrained(model).eval()
        else:
            raise ValueError(f"unknown depth backend: {backend!r}")

    def _infer(self, x):
        if self.backend == "onnx":
            out = self._session.run(None, {self._input_name: x})[0]
        else:
            with self._torch.inference_mode():
                out = self._model(pixel_values=self._torch.from_numpy(x)).predicted_depth
            out = out.numpy()
        return np.asarray(out, dtype=np.float32).reshape(out.shape[-2:])

    def predict(self, rgb):
        depth = self._infer(preprocess(rgb, self.input_width))
        return cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def normalize(depth, low_pct=2, high_pct=98, gamma=1.0):
    """Relative depth -> 0..1 (1 = nearest), clipping outliers. The scale is per frame.

    The model's output is inverse depth, so far things are squashed together near 0.
    gamma < 1 spreads them out (0 and 1 stay put)."""
    lo, hi = np.percentile(depth, [low_pct, high_pct])
    if hi - lo < 1e-6:
        return np.zeros_like(depth, dtype=np.float32)
    return (np.clip((depth - lo) / (hi - lo), 0.0, 1.0) ** gamma).astype(np.float32)


def depth_to_jpeg(depth, width=320, quality=60, colormap=None, gamma=1.0):
    """Render a depth map as JPEG bytes.

    Grayscale by default, near = bright, far = dark. Pass an OpenCV colormap
    (e.g. cv2.COLORMAP_INFERNO) for colour. gamma < 1 shows more detail in the
    distance (see normalize).
    """
    img = (normalize(depth, gamma=gamma) * 255).astype(np.uint8)
    h = round(width * img.shape[0] / img.shape[1])
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    if colormap is not None:
        img = cv2.applyColorMap(img, colormap)
    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return jpeg.tobytes()


def depth_to_jpeg_b64(depth, width=320, quality=60, colormap=None, gamma=1.0):
    """Render a depth map as a base64 JPEG for the vision model (see depth_to_jpeg).
    If you pass a colormap here, keep the prompt in sync."""
    return base64.b64encode(depth_to_jpeg(depth, width, quality, colormap, gamma)).decode("utf-8")
