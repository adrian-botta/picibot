import numpy as np
import pytest

import picibot


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake(name):
        def move(speed, duration, guard=None):
            log.append((name, speed, duration, guard))
            return True
        return move

    monkeypatch.setattr(picibot, "ACTIONS", {n: fake(n) for n in picibot.ACTIONS})
    monkeypatch.setattr(picibot.time, "sleep", lambda s: log.append(("sleep", s)))
    return log


def test_unknown_action_pauses(calls):
    picibot.execute_action({"action": "moonwalk", "speed": "fast", "duration": 2})
    assert calls == [("sleep", 2.0)]


def test_bad_duration_pauses_safely(calls):
    picibot.execute_action({"action": "pause", "duration": "soon"})
    assert calls == [("sleep", 1.0)]


def test_forward_and_zigzag_are_guarded(calls):
    picibot.execute_action({"action": "forward", "speed": "fast", "duration": 9})
    picibot.execute_action({"action": "zigzag", "speed": "slow", "duration": 1})
    picibot.execute_action({"action": "turn_left", "speed": "slow", "duration": 1})
    (n1, s1, d1, g1), (n2, s2, _, g2), (n3, _, _, g3) = calls
    assert (n1, s1, d1) == ("forward", 1.0, 3.0)
    assert (n2, s2) == ("zigzag", 0.5)
    assert g1 is picibot.obstacle_ahead and g2 is picibot.obstacle_ahead
    assert n3 == "turn_left" and g3 is None


def test_api_error_falls_back_to_pause(monkeypatch):
    class Broken:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise ConnectionError("offline")

    monkeypatch.setattr(picibot, "client", Broken)
    assert picibot.ask_ai("p", "img", "t")["action"] == "pause"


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


def test_next_mode_hands_over_and_back(monkeypatch):
    monkeypatch.setattr(picibot, "SEARCH", True)
    monkeypatch.setattr(picibot, "LOST_AFTER_S", 20)
    assert picibot.next_mode("play", True, 0, 50) == ("play", 50)
    assert picibot.next_mode("play", False, 50, 65) == ("play", 50)     # brief look away
    assert picibot.next_mode("play", False, 50, 71) == ("search", 50)   # gone: search again
    assert picibot.next_mode("search", True, 50, 80) == ("play", 80)


def test_next_mode_without_search_keeps_playing(monkeypatch):
    monkeypatch.setattr(picibot, "SEARCH", False)
    assert picibot.next_mode("play", False, 0, 1000) == ("play", 0)


def test_camera_fov_is_the_standard_lens():
    assert picibot.CAMERA_HFOV_DEG == 66
