import numpy as np

import picibot


def test_api_error_falls_back_to_pause(monkeypatch):
    class Broken:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise ConnectionError("offline")

    monkeypatch.setattr(picibot, "client", Broken)
    assert picibot.ask_ai("p", "img", "t")["legs"][0]["go"] == "pause"


def test_depth_mode_sends_no_photo(monkeypatch):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :, 0] = 200  # a distinctive "photo"

    class FakeDepth:
        def predict(self, rgb):
            return np.tile(np.linspace(0, 1, 640, dtype=np.float32), (480, 1))

    class FakeCats:
        def detect(self, rgb):
            return []

    monkeypatch.setattr(picibot, "VISION_INPUT", "depth")
    monkeypatch.setattr(picibot, "depth_estimator", FakeDepth())
    monkeypatch.setattr(picibot, "cat_detector", FakeCats())
    prompt, image_b64, text = picibot.perceive(frame)
    assert prompt == picibot.DEPTH_PROMPT
    assert image_b64 != picibot.photo_to_b64(frame)
    assert "no cat in view" in text

    import base64, cv2
    img = cv2.imdecode(np.frombuffer(base64.b64decode(image_b64), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.ndim == 2  # grayscale depth, not the colour photo
    assert img.shape[1] == picibot.DEPTH_IMAGE_WIDTH


def test_model_is_reminded_of_its_last_move_and_plan(monkeypatch):
    seen = {}

    def fake_ask(prompt, image_b64, text):
        seen["text"] = text
        return {"legs": [{"go": "spin"}], "reasoning": "r", "plan": "p"}

    monkeypatch.setattr(picibot, "perceive", lambda f, c, d: ("prompt", "img", "Cat detector: x."))
    monkeypatch.setattr(picibot, "ask_ai", fake_ask)
    monkeypatch.setattr(picibot, "client", object())
    last = {"legs": [{"go": "zigzag", "speed": "fast", "seconds": 2},
                     {"go": "heading", "heading_deg": -40, "seconds": 1}],
            "plan": "then bolt left", "doing": "Zigzag, fast, 2.0 s, 1.2 s left"}
    answer, told = picibot.think(None, [], None, last)
    assert answer["legs"][0]["go"] == "spin"
    assert told == seen["text"]
    assert told.startswith("Your current plan: Zigzag, fast, 2.0 s, then head 40° left, slow, "
                           "1.0 s. Doing now: Zigzag, fast, 2.0 s, 1.2 s left. "
                           "Your plan after that: then bolt left")
    assert told.endswith("Cat detector: x.")
    _, first = picibot.think(None, [], None, None)
    assert first == "Cat detector: x."


def test_no_vision_model_means_pause(monkeypatch):
    monkeypatch.setattr(picibot, "perceive", lambda f, c, d: ("prompt", "img", "t"))
    monkeypatch.setattr(picibot, "client", None)
    answer, _ = picibot.think(None, [], None)
    assert answer["legs"][0]["go"] == "pause"


def test_prompt_asks_for_reasons_and_a_plan():
    assert '"plan"' in picibot.ACTION_RULES and '"reasoning"' in picibot.ACTION_RULES
    import autopilot
    for go in autopilot.GOALS + autopilot.TRICKS:
        assert f'"{go}"' in picibot.ACTION_RULES  # every leg the robot understands is offered


def test_camera_fov_is_the_standard_lens():
    assert picibot.CAMERA_HFOV_DEG == 66
