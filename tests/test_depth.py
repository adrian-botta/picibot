import base64

import cv2
import numpy as np
import pytest

import depth


def test_model_input_shape_is_multiple_of_14_and_keeps_aspect():
    h, w = depth.model_input_shape(480, 640, 308)
    assert (h % 14, w % 14) == (0, 0)
    assert w == 308 and abs(h / w - 0.75) < 0.05


def test_preprocess_layout():
    x = depth.preprocess(np.full((480, 640, 3), 128, np.uint8), 252)
    assert x.dtype == np.float32 and x.shape[:2] == (1, 3) and x.shape[2:] == (196, 252)


def test_normalize_near_is_one():
    d = np.tile(np.arange(100, dtype=np.float32), (10, 1))
    n = depth.normalize(d)
    assert n.min() == 0.0 and n.max() == 1.0 and n[0, -1] == 1.0
    assert not depth.normalize(np.ones((4, 4))).any()


def test_normalize_gamma_lifts_far_keeps_ends():
    d = np.arange(101, dtype=np.float32)
    lin, g = depth.normalize(d, 0, 100), depth.normalize(d, 0, 100, gamma=0.5)
    assert (g[0], g[-1]) == (0.0, 1.0)
    assert g[25] > lin[25]


def test_depth_jpeg_size():
    b64 = depth.depth_to_jpeg_b64(np.random.rand(480, 640).astype(np.float32), width=320)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape == (240, 320)


def test_onnx_backend_plumbing(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    # Stand-in model: mean over colour channels -> 1 x h x w "depth"
    node = helper.make_node("ReduceMean", ["pixel_values"], ["predicted_depth"], axes=[1], keepdims=0)
    graph = helper.make_graph(
        [node], "fake_depth",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("predicted_depth", TensorProto.FLOAT, [1, "h", "w"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "fake.onnx"
    onnx.save(model, path)

    est = depth.DepthEstimator("onnx", str(path), input_width=252, threads=1)
    out = est.predict(np.random.randint(0, 255, (480, 640, 3), np.uint8))
    assert out.shape == (480, 640) and out.dtype == np.float32
