import numpy as np

import cat_detector as cd


def raw_with_cat(size=416, cell=(10, 5), stride=8, wh_px=(64, 48), score=0.9):
    """Fake YOLOX output with one confident cat at a known grid cell."""
    n_rows = sum((size // s) ** 2 for s in cd.STRIDES)
    raw = np.zeros((n_rows, 85), np.float32)
    raw[:, 2:4] = -10  # tiny boxes elsewhere
    gx, gy = cell
    idx = gy * (size // stride) + gx  # stride 8 grid comes first
    raw[idx, 0:2] = 0.5
    raw[idx, 2:4] = np.log(np.array(wh_px) / stride)
    raw[idx, 4] = 1.0
    raw[idx, 5 + cd.COCO_CAT] = score
    raw[idx + 1, 4] = 1.0
    raw[idx + 1, 5 + 16] = 0.95  # a dog next to it: must be ignored
    return raw


def test_decode_finds_cat_box():
    boxes, scores = cd.decode(raw_with_cat(), 416, cd.COCO_CAT, 0.35)
    assert len(scores) == 1
    cx, cy = (10 + 0.5) * 8, (5 + 0.5) * 8
    np.testing.assert_allclose(boxes[0], [cx - 32, cy - 24, cx + 32, cy + 24], atol=1e-3)


def test_nms_drops_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    kept = cd.nms(boxes, np.array([0.9, 0.8, 0.7]))
    assert kept == [0, 2]


def test_letterbox_scale_and_padding():
    x, scale = cd.letterbox(np.zeros((480, 640, 3), np.uint8), 416)
    assert x.shape == (1, 3, 416, 416) and scale == 416 / 640
    assert x[0, 0, -1, 0] == 114  # padding below the image


def test_bearing():
    assert cd.bearing_deg(320, 640, 102) == 0
    assert abs(cd.bearing_deg(640, 640, 102) - 51) < 1e-6
    assert cd.bearing_deg(0, 640, 102) < 0


def test_describe():
    assert cd.describe_cat([], 640, 480, 102) == "Cat detector: no cat in view."
    det = cd.Detection(480, 240, 640, 480, 0.8)
    depth01 = np.zeros((480, 640), np.float32)
    depth01[240:, 480:] = 0.9
    text = cd.describe_cat([det, det], 640, 480, 102, depth01)
    assert "to the right" in text and "fills 12%" in text and "nearness 0.90" in text
    assert "1 more cat" in text
