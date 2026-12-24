import json
import threading
import time

import numpy as np
import pytest

import autopilot
from autopilot import Autopilot, Gate, GatedMotors, Runner, Stopped, Thoughts


class Cat:
    """A detection like cat_detector.Detection."""

    def __init__(self, x1=400, y1=200, x2=560, y2=440, score=0.8):
        self.x1, self.y1, self.x2, self.y2, self.score = x1, y1, x2, y2, score

    @property
    def center_x(self):
        return (self.x1 + self.x2) / 2

    def area_fraction(self, w, h):
        return (self.x2 - self.x1) * (self.y2 - self.y1) / (w * h)


class FakeRobot:
    """Motors, clock, camera and models in one: every move advances the clock."""

    def __init__(self, cat_from=0, obstacle_on=()):
        self.t = 0.0
        self.moves = []
        self.stops = 0
        self.looks = 0
        self.cat_from = cat_from        # cat is in frames from this look on (None = never)
        self.obstacle_on = set(obstacle_on)
        self.obstacle_calls = 0

    def _move(self, name):
        def move(speed=1.0, duration=None, guard=None):
            self.moves.append((name, speed, duration, guard is not None))
            if guard is not None and guard():
                return False
            self.t += duration or 0
            return True
        return move

    def __getattr__(self, name):
        if name in autopilot.MOVES:
            return self._move(name)
        raise AttributeError(name)

    def stop(self):
        self.stops += 1

    def clock(self):
        return self.t

    def capture(self):
        self.looks += 1
        return np.zeros((480, 640, 3), np.uint8)

    def find_cats(self, frame):
        return [Cat()] if self.cat_from is not None and self.looks > self.cat_from else []

    def depth(self, frame):
        d = np.full((480, 640), 0.9, np.float32)
        d[:, 480:] = 0.1  # open on the right
        return d

    def obstacle_ahead(self):
        self.obstacle_calls += 1
        return self.obstacle_calls in self.obstacle_on


def make(robot, think, gate=None, events=None, **kw):
    gate = gate or Gate(robot.stop)
    kw.setdefault("decision_interval", 0)
    return Autopilot(robot.capture, robot.find_cats, robot.depth, lambda d: d, think, robot,
                     robot.obstacle_ahead, 66, gate, report=(events.append if events is not None
                                                             else None),
                     clock=robot.clock, **kw), gate


# ── The gate ──────────────────────────────────────────────

def test_closed_gate_stops_motors_and_refuses_moves():
    robot = FakeRobot()
    gate = Gate(robot.stop)
    m = GatedMotors(robot, gate)
    assert m.forward(speed=0.5, duration=1)
    assert gate.close() is True
    assert robot.stops == 1
    with pytest.raises(Stopped):
        m.turn_left(speed=0.8, duration=1)
    assert [n for n, *_ in robot.moves] == ["forward"]
    assert gate.close() is False  # already closed


def test_every_gated_move_gets_a_stop_guard_and_keeps_its_own():
    robot = FakeRobot()
    gate = Gate(robot.stop)
    m = GatedMotors(robot, gate)
    m.turn_right(speed=0.8, duration=1)                 # no guard asked for: still stoppable
    m.forward(speed=0.5, duration=1, guard=lambda: True)  # its own guard still works
    assert robot.moves[0][3] and robot.moves[1][3]
    assert m.forward(speed=0.5, duration=1, guard=lambda: True) is False


def test_gate_cuts_a_real_move_short(monkeypatch):
    import motors
    gate = Gate(motors.stop)
    m = GatedMotors(motors, gate)
    threading.Timer(0.1, gate.close).start()
    t = time.monotonic()
    with pytest.raises(Stopped):
        m.forward(speed=0.5, duration=5)
    assert time.monotonic() - t < 1.0
    assert motors.left_motor.state == motors.right_motor.state == "stopped"


def test_gate_sleep_wakes_up_when_closed():
    gate = Gate(lambda: None)
    threading.Timer(0.05, gate.close).start()
    t = time.monotonic()
    with pytest.raises(Stopped):
        gate.sleep(5)
    assert time.monotonic() - t < 1.0


def test_gated_motors_only_expose_timed_moves():
    m = GatedMotors(FakeRobot(), Gate(lambda: None))
    with pytest.raises(AttributeError):
        m.drive
    with pytest.raises(TypeError):
        m.forward(speed=1.0)  # a move with no duration would be left running


# ── One move from the vision model's answer ───────────────

@pytest.fixture
def calls():
    log = []

    def fake(name):
        def move(speed, duration, guard=None):
            log.append((name, speed, duration, guard))
            return True
        return move
    actions = {n: fake(n) for n in autopilot.MOVES}
    sleep = lambda s: log.append(("sleep", s))  # noqa: E731
    return log, actions, sleep


def test_unknown_action_pauses(calls):
    log, actions, sleep = calls
    done = autopilot.execute_action({"action": "moonwalk", "speed": "fast", "duration": 2},
                                    actions, None, sleep, lambda: None)
    assert done == ("pause", True)
    assert log == [("sleep", 2.0)]


def test_bad_duration_or_answer_pauses_safely(calls):
    log, actions, sleep = calls
    autopilot.execute_action({"action": "pause", "duration": "soon"}, actions, None, sleep,
                             lambda: None)
    autopilot.execute_action("not a dict", actions, None, sleep, lambda: None)
    autopilot.execute_action({"action": "forward", "duration": "nan"}, actions, None, sleep,
                             lambda: None)
    assert log[:2] == [("sleep", 1.0), ("sleep", 1.0)]
    assert log[2][:3] == ("forward", 0.5, 1.0)


def test_forward_and_zigzag_are_guarded(calls):
    log, actions, sleep = calls
    guard = object()
    for a in ({"action": "forward", "speed": "fast", "duration": 9},
              {"action": "zigzag", "speed": "slow", "duration": 1},
              {"action": "turn_left", "speed": "slow", "duration": 1}):
        autopilot.execute_action(a, actions, guard, sleep, lambda: None)
    (n1, s1, d1, g1), (n2, s2, _, g2), (n3, _, _, g3) = log
    assert (n1, s1, d1) == ("forward", 1.0, 3.0)
    assert (n2, s2) == ("zigzag", 0.5)
    assert g1 is guard and g2 is guard
    assert n3 == "turn_left" and g3 is None


def test_next_mode_hands_over_and_back():
    nm = lambda *a: autopilot.next_mode(*a, search=True, lost_after_s=20)  # noqa: E731
    assert nm("play", True, 0, 50) == ("play", 50)
    assert nm("play", False, 50, 65) == ("play", 50)     # brief look away
    assert nm("play", False, 50, 71) == ("search", 50)   # gone: search again
    assert nm("search", True, 50, 80) == ("play", 80)
    assert autopilot.next_mode("play", False, 0, 1000, False, 20) == ("play", 0)


# ── The log the phone reads ───────────────────────────────

def test_thoughts_keep_latest_and_log():
    th = Thoughts(keep=3, clock=lambda: 100.0)
    th({"kind": "phase", "text": "Exploring"})
    th({"kind": "cats", "cats": [], "log": False})
    for i in range(3):
        th({"kind": "decision", "text": f"move {i}"})
    now = th.now()
    assert now["cats"]["cats"] == [] and now["decision"]["text"] == "move 2"
    log = th.since(0)
    assert [e["text"] for e in log] == ["move 0", "move 1", "move 2"]  # oldest dropped, cats not kept
    assert th.since(log[-1]["seq"]) == []
    assert "log" not in log[0] and log[0]["t"] == 100.0
    th.clear_now()
    assert th.now() == {} and len(th.since(0)) == 3


# ── A whole run ───────────────────────────────────────────

def test_run_searches_plays_reports_and_stops():
    robot = FakeRobot(cat_from=0)
    events, thought = [], []

    def think(frame, cats, depth, last):
        thought.append((len(cats), depth is not None, last))
        if len(thought) == 3:
            gate.close()  # Stop pressed while the model was thinking
        return ({"action": "zigzag", "speed": "fast", "duration": 1,
                 "reasoning": "Cat is close", "plan": "Spin, then dart off"}, "Cat detector: ...")

    pilot, gate = make(robot, think, events=events)
    pilot.run()  # returns once stopped

    assert len(thought) == 3
    assert thought[0][2] is None and thought[1][2]["plan"] == "Spin, then dart off"
    assert all(n == 1 and has_depth for n, has_depth, _ in thought)
    kinds = [e["kind"] for e in events]
    assert "cats" in kinds and "depth" in kinds
    spotted = [e for e in events if e["kind"] == "decision" and e.get("by") == "pi"
               and e["text"].startswith("Cat spotted")]
    assert spotted
    ai = [e for e in events if e.get("by") == "ai"]
    assert len(ai) == 2  # the third answer came after Stop and wasn't acted on
    assert ai[0]["text"] == "Zigzag, fast, for 1.0 s"
    assert ai[0]["why"] == "Cat is close" and ai[0]["plan"] == "Spin, then dart off"
    assert [m[0] for m in robot.moves] == ["zigzag", "zigzag"]
    assert all(guarded for *_, guarded in robot.moves)
    assert events[-1]["kind"] == "phase" and events[-1]["text"] == "Stopped"
    assert robot.stops >= 2  # the gate and the run's own final stop
    json.dumps(events)  # all plain data, ready for the phone


def test_depth_report_points_at_open_floor():
    robot = FakeRobot()
    events = []
    pilot, _ = make(robot, None, events=events)
    pilot._depth(robot.capture())
    (e,) = events
    assert len(e["sectors"]) == 7 and e["sectors"][-1] < e["sectors"][0]
    assert e["open_bearing"] > 15 and e["open_x"] > 0.7
    assert "right" in e["text"]


def test_cat_report_has_box_and_direction():
    robot = FakeRobot(cat_from=0)
    events = []
    pilot, _ = make(robot, None, events=events)
    pilot._find_cats(robot.capture())
    (cat,) = events[0]["cats"]
    assert cat["box"] == [0.625, 0.417, 0.875, 0.917]
    assert cat["bearing"] > 0 and "right" in cat["text"] and cat["score"] == 0.8


def test_obstacle_backs_away_first():
    robot = FakeRobot(obstacle_on={1})
    events = []

    def think(frame, cats, depth, last):
        gate.close()
        return {"action": "pause"}, ""

    pilot, gate = make(robot, think, events=events, search=False)
    pilot.run()
    assert [m[0] for m in robot.moves[:2]] == ["backward", "turn_left"]
    assert events[0]["kind"] == "safety"


def test_photo_mode_has_no_cat_detector_or_depth():
    robot = FakeRobot()
    seen = []

    def think(frame, cats, depth, last):
        seen.append((cats, depth))
        gate.close()
        return {"action": "pause"}, ""

    gate = Gate(robot.stop)
    pilot = Autopilot(robot.capture, None, None, None, think, robot, robot.obstacle_ahead, 66,
                      gate, search=False, decision_interval=0, play_depth=False, clock=robot.clock)
    pilot.run()
    assert seen == [(None, None)]


def test_error_is_reported_then_raised_and_motors_stop():
    robot = FakeRobot()
    events = []

    def think(*a):
        raise RuntimeError("camera unplugged")

    pilot, _ = make(robot, think, events=events, search=False)
    with pytest.raises(RuntimeError):
        pilot.run()
    assert events[-1]["kind"] == "error" and "camera unplugged" in events[-1]["text"]
    assert robot.stops >= 1


# ── Running it on a thread, for the phone ─────────────────

class SleepyPilot:
    def __init__(self, gate, report):
        self.gate, self.report = gate, report

    def run(self):
        try:
            while True:
                self.gate.sleep(10)
        except Stopped:
            self.report({"kind": "phase", "text": "Stopped"})


def test_runner_starts_once_and_stops_fast():
    stops, events = [], []
    r = Runner(SleepyPilot, lambda: stops.append(1), events.append)
    assert not r.running and not r.stop()
    assert r.start()
    assert r.running and not r.stopping
    assert not r.start()  # one run at a time
    t = time.monotonic()
    assert r.stop()
    r.join(2)
    assert time.monotonic() - t < 1.0
    assert not r.running and stops and events[-1]["text"] == "Stopped"
    assert r.start()  # a new run gets a new gate
    r.stop()
    r.join(2)


def test_runner_survives_a_crashing_run():
    class Crash:
        def __init__(self, gate, report):
            pass

        def run(self):
            raise RuntimeError("boom")
    r = Runner(Crash, lambda: None, lambda e: None)
    r.start()
    r.join(2)
    assert not r.running
