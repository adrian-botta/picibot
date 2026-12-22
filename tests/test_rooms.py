from datetime import datetime, timedelta

import numpy as np
import pytest

import rooms


def room_frame(colour, seed, stripe=None):
    """A fake 'room': mostly one colour with some noise, optionally a dark stripe."""
    rng = np.random.default_rng(seed)
    img = np.clip(np.array(colour) + rng.normal(0, 12, (480, 640, 3)), 0, 255).astype(np.uint8)
    if stripe is not None:
        img[:, stripe:stripe + 80] //= 3
    return img


KITCHEN = (220, 210, 190)
BEDROOM = (90, 70, 140)


@pytest.fixture
def model():
    return rooms.RoomModel({
        "kitchen": [rooms.fingerprint(room_frame(KITCHEN, i, 100 * i)) for i in range(4)],
        "bedroom": [rooms.fingerprint(room_frame(BEDROOM, 10 + i, 100 * i)) for i in range(4)],
    })


def test_clean_room_name():
    assert rooms.clean_room_name("  Living Room! ") == "living-room"
    assert rooms.clean_room_name("../..") == ""


def test_fingerprint_shape_and_scale():
    hist, thumb = rooms.fingerprint(room_frame(KITCHEN, 0, 50))
    assert hist.shape == (rooms.COLOR_LEVELS ** 3,) and hist.sum() == pytest.approx(1)
    assert np.linalg.norm(thumb) == pytest.approx(1, abs=1e-5)
    # 4-channel frames (some picamera2 formats) work too
    assert rooms.fingerprint(np.zeros((480, 640, 4), np.uint8))[0].sum() == pytest.approx(1)


def test_same_frame_is_most_similar():
    a = rooms.fingerprint(room_frame(KITCHEN, 0, 50))
    b = rooms.fingerprint(room_frame(BEDROOM, 1, 50))
    assert rooms.similarity(a, a) == pytest.approx(1)
    assert rooms.similarity(a, b) < 0.6


def test_guess_room(model):
    assert model.guess([room_frame(KITCHEN, 99, 300)]) == "kitchen"
    assert model.guess([room_frame(BEDROOM, 98, 450), room_frame(BEDROOM, 97, 20)]) == "bedroom"
    assert model.guess([]) is None


def test_unsure_when_rooms_look_alike():
    same = [rooms.fingerprint(room_frame(KITCHEN, i, 200)) for i in range(3)]
    model = rooms.RoomModel({"kitchen": same, "pantry": same})
    assert model.guess([room_frame(KITCHEN, 50, 200)]) is None


def test_load_and_save(tmp_path):
    pytest.importorskip("cv2")
    assert rooms.RoomModel.load(str(tmp_path / "nothing")) is None
    rooms.save_photo(str(tmp_path), "kitchen", room_frame(KITCHEN, 0, 100))
    rooms.save_photo(str(tmp_path), "bedroom", room_frame(BEDROOM, 1, 100))
    model = rooms.RoomModel.load(str(tmp_path))
    assert model.names == ["bedroom", "kitchen"]
    assert model.guess([room_frame(BEDROOM, 5, 300)]) == "bedroom"


def test_hours_apart_wraps_midnight():
    assert rooms._hours_apart(datetime(2026, 1, 1, 23, 30), datetime(2026, 1, 2, 0, 30)) == 1


def test_habits_favour_where_she_naps(tmp_path):
    log = tmp_path / "sightings.csv"
    h = rooms.Habits(["bedroom", "kitchen", "office"], str(log))
    day = datetime(2026, 12, 1, 14, 0)
    for i in range(5):
        h.saw_cat("bedroom", day + timedelta(days=i, minutes=10 * i))
    h.saw_cat("kitchen", day.replace(hour=7))
    at_2pm = datetime(2026, 12, 20, 14, 15)
    assert h.dwell_factor("bedroom", at_2pm) == rooms.DWELL_RANGE[1]
    assert h.dwell_factor("office", at_2pm) == rooms.DWELL_RANGE[0]
    assert h.dwell_factor(None, at_2pm) == 1.0

    # the log survives a restart
    h2 = rooms.Habits(["bedroom", "kitchen", "office"], str(log))
    assert len(h2.sightings) == 6
    assert h2.likelihood("bedroom", at_2pm) == h.likelihood("bedroom", at_2pm)


def test_no_sightings_means_even_odds(tmp_path):
    h = rooms.Habits(["bedroom", "kitchen"], str(tmp_path / "s.csv"))
    assert h.dwell_factor("kitchen", datetime(2026, 12, 1, 9)) == 1.0


def test_just_checked_room_gets_a_shorter_stop(tmp_path):
    h = rooms.Habits(["bedroom", "kitchen"], str(tmp_path / "s.csv"))
    t = datetime(2026, 12, 1, 9)
    h.checked("kitchen", t)
    assert h.dwell_factor("kitchen", t + timedelta(minutes=5)) == 0.5
    assert h.dwell_factor("kitchen", t + timedelta(minutes=rooms.RECHECK_MIN + 1)) == 1.0


def test_damaged_log_line_is_skipped(tmp_path):
    log = tmp_path / "s.csv"
    log.write_text("garbage\n2026-12-01T14:00:00,bedroom\n")
    assert len(rooms.Habits(["bedroom"], str(log)).sightings) == 1


def test_unknown_room_sighting_is_logged_but_not_counted(tmp_path):
    h = rooms.Habits(["bedroom", "kitchen"], str(tmp_path / "s.csv"))
    t = datetime(2026, 12, 1, 14)
    h.saw_cat(None, t)
    assert h.sightings == [(t, "unknown")]
    assert h.likelihood("bedroom", t) == 0.5
