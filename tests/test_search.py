from datetime import datetime

import numpy as np
import pytest

import search


class FakeRobot:
    """Motors, clock and camera in one: every move or sleep advances the clock."""

    def __init__(self, cat_at=None, obstacle_at=()):
        self.t = 0.0
        self.log = []
        self.cat_at = cat_at          # cat appears in frames captured at or after this time
        self.obstacle_at = set(obstacle_at)
        self.frames = 0

    def _move(self, name):
        def move(speed=1.0, duration=None, guard=None):
            self.log.append((name, round(duration or 0, 3), guard is not None))
            if guard is not None and guard():
                return False
            self.t += duration or 0
            return True
        return move

    def __getattr__(self, name):
        if name in ("forward", "backward", "turn_left", "turn_right"):
            return self._move(name)
        raise AttributeError(name)

    def stop(self):
        self.log.append(("stop", 0, False))

    def sleep(self, s):
        self.t += s

    def clock(self):
        return self.t

    def capture(self):
        self.frames += 1
        return np.zeros((48, 64, 3), np.uint8)

    def find_cats(self, frame):
        return ["cat"] if self.cat_at is not None and self.t >= self.cat_at else []

    def depth01(self, frame):
        d = np.full((48, 64), 0.9, np.float32)
        d[:, 48:] = 0.1  # open on the right
        return d

    def obstacle_ahead(self):
        return self.frames in self.obstacle_at


def searcher(robot, **kw):
    return search.Searcher(robot.capture, robot.find_cats, robot.depth01, robot.obstacle_ahead,
                           robot, 66, sleep=robot.sleep, clock=robot.clock, **kw)


def test_open_bearing_picks_open_side():
    d = np.full((480, 640), 0.9, np.float32)
    d[:, :100] = 0.05  # open far left
    assert search.open_bearing(d, 66) < -20
    assert search.open_bearing(d[:, ::-1], 66) > 20


def test_open_bearing_prefers_straight_when_all_alike():
    assert search.open_bearing(np.full((480, 640), 0.5, np.float32), 66) == pytest.approx(0, abs=1)


def test_open_bearing_counts_a_thin_obstacle():
    d = np.full((480, 640), 0.2, np.float32)
    d[:, 300:330] = 1.0  # chair leg straight ahead
    assert abs(search.open_bearing(d, 66)) > 5


def test_open_bearing_ignores_floor_and_ceiling():
    d = np.full((480, 640), 0.3, np.float32)
    d[400:, 270:370] = 1.0  # near floor straight ahead, below the band
    d[:60, 270:370] = 1.0   # something above it
    assert search.open_bearing(d, 66) == pytest.approx(0, abs=1)


def test_turn_by_is_timed_and_skips_tiny_turns():
    robot = FakeRobot()
    search.turn_by(robot, 3)
    search.turn_by(robot, 100)
    search.turn_by(robot, -50)
    assert robot.log == [("turn_right", round(100 / search.TURN_DEG_PER_S, 3), False),
                         ("turn_left", round(50 / search.TURN_DEG_PER_S, 3), False)]


def test_scan_covers_a_full_circle():
    n = search.scan_steps(66)
    assert n * 66 * search.SCAN_OVERLAP >= 360
    robot = FakeRobot()
    frames = []
    assert searcher(robot).scan(frames) is None
    turns = [d for name, d, _ in robot.log if name.startswith("turn")]
    assert len(frames) == n
    assert sum(turns) * search.TURN_DEG_PER_S == pytest.approx(360 * (n - 1) / n, abs=1)


def test_drive_leg_heads_for_open_space_with_guarded_steps():
    robot = FakeRobot()
    assert searcher(robot).drive_leg() is None
    assert search.LEG_S[0] <= robot.t <= search.LEG_S[1] + 2
    forwards = [g for name, _, g in robot.log if name == "forward"]
    assert forwards and all(forwards)  # every forward step has the obstacle guard
    assert ("turn_right" in [name for name, _, _ in robot.log])  # open side is right


def test_obstacle_backs_up_and_turns():
    robot = FakeRobot(obstacle_at={1})
    searcher(robot).drive_leg()
    names = [name for name, _, _ in robot.log]
    assert names[0] == "backward" and names[1] in ("turn_left", "turn_right")


def test_search_returns_when_cat_seen_while_waiting():
    robot = FakeRobot(cat_at=search.LEG_S[1] + 30)
    frame, cats = searcher(robot).search()
    assert cats == ["cat"]
    assert robot.log[-1][0] == "stop"
    names = [name for name, _, _ in robot.log]
    assert "forward" in names  # it explored first


def test_search_returns_straight_away_if_cat_in_view():
    robot = FakeRobot(cat_at=0)
    searcher(robot).search()
    assert [name for name, _, _ in robot.log] == ["stop"]


def test_sector_clutter_left_to_right():
    d = np.full((480, 640), 0.9, np.float32)
    d[:, 540:] = 0.05  # open far right
    sectors = search.sector_clutter(d, 66)
    assert len(sectors) == search.N_SECTORS
    bearings = [b for b, _ in sectors]
    assert bearings == sorted(bearings) and bearings[0] < 0 < bearings[-1]
    assert sectors[-1][1] < 0.1 < sectors[0][1]


def test_search_says_what_it_is_doing():
    robot = FakeRobot(cat_at=search.LEG_S[1] + 30)
    events = []
    searcher(robot, report=events.append).search()
    phases = [e["text"] for e in events if e["kind"] == "phase" and e["log"]]
    assert phases[0] == "Exploring" and "Looking all around" in phases
    assert any(t.startswith("Searching here") for t in phases)
    steps = [e for e in events if e["kind"] == "decision" and not e["log"]]
    assert steps and "toward the most open floor" in steps[0]["text"]
    assert "right" in steps[0]["text"]  # the open side
    assert events[-1]["text"].startswith("Cat spotted") and events[-1]["log"]


def test_jiggle_stays_in_place():
    robot = FakeRobot()
    assert searcher(robot).jiggle(2) is None
    assert {name for name, _, _ in robot.log} == {"turn_left", "turn_right", "stop"}


class FakeRooms:
    names = ["bedroom", "kitchen"]

    def guess(self, frames):
        return "bedroom"


class FakeHabits:
    def __init__(self, factor):
        self.factor = factor
        self.seen = []
        self.checked_rooms = []

    def dwell_factor(self, room, when):
        return self.factor

    def checked(self, room, when):
        self.checked_rooms.append(room)

    def saw_cat(self, room, when):
        self.seen.append(room)


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_stop_length_follows_habits(factor):
    robot = FakeRobot()
    habits = FakeHabits(factor)
    s = searcher(robot, rooms=FakeRooms(), habits=habits, now=lambda: datetime(2026, 1, 1, 14))
    assert s.stop_and_look() is None
    n = search.scan_steps(66)
    scan_time = (n - 1) * (search.SETTLE_S + 360 / n / search.TURN_DEG_PER_S)
    expected = (search.JIGGLE_S + search.WAIT_S) * factor
    assert expected <= robot.t - scan_time <= expected + 1
    assert habits.checked_rooms == ["bedroom"]


def test_sighting_logged_with_room():
    robot = FakeRobot(cat_at=0)
    habits = FakeHabits(1.0)
    searcher(robot, rooms=FakeRooms(), habits=habits).search()
    assert habits.seen == ["bedroom"]
