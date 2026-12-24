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
        self.drives = []                # steering's wheel powers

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

    def drive(self, left, right):
        self.drives.append((left, right))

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
    kw.setdefault("min_frame_s", 0)
    kw.setdefault("think_in_background", False)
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


# ── The model's plan ──────────────────────────────────────

def test_unknown_or_broken_answers_pause():
    pause = [autopilot.PAUSE_LEG]
    assert autopilot.parse_plan("not a dict") == pause
    assert autopilot.parse_plan({"action": "forward"}) == pause   # the old format
    assert autopilot.parse_plan({"legs": []}) == pause
    (leg,) = autopilot.parse_plan({"legs": [{"go": "moonwalk", "seconds": 2}]})
    assert leg.go == "pause" and leg.seconds == 2


def test_plan_is_clamped():
    legs = autopilot.parse_plan({"legs": [
        {"go": "heading", "heading_deg": 999, "speed": "fast", "seconds": 9},
        {"go": "cat", "heading_deg": "nan", "seconds": "soon"},
        "junk",
        {"go": "spin"}]})
    assert len(legs) == autopilot.MAX_LEGS
    assert (legs[0].heading_deg, legs[0].speed, legs[0].seconds) == (180, 1.0, 3.0)
    assert (legs[1].go, legs[1].heading_deg, legs[1].speed, legs[1].seconds) == ("cat", 0, 0.5, 1.0)
    assert legs[2].go == "pause"


def test_plan_reads_well_on_the_phone():
    answer = {"legs": [{"go": "heading", "heading_deg": 20, "seconds": 2},
                       {"go": "spin", "speed": "fast", "seconds": 1}]}
    assert autopilot.describe_plan(answer) == "Head 20° right, slow, 2.0 s, then spin, fast, 1.0 s"
    assert autopilot.describe_plan({}) == "Pause, 1.0 s"


# ── Steering maths ────────────────────────────────────────

def test_arc_powers_slow_the_inside_wheel():
    assert autopilot.arc_powers(0, 0.5, 30) == (0.5, 0.5)
    left, right = autopilot.arc_powers(30, 1.0, 30)
    assert left == 1.0 and right == pytest.approx(1 - autopilot.STEER_GAIN)
    left, right = autopilot.arc_powers(-15, 1.0, 30)
    assert right == 1.0 and 0 < left < 1


def test_yaw_rate_matches_search_turns():
    import search
    assert autopilot.yaw_rate(search.TURN_SPEED, -search.TURN_SPEED) == search.TURN_DEG_PER_S
    assert autopilot.yaw_rate(0.5, 0.5) == 0
    assert autopilot.yaw_rate(0.2, 0.6) < 0  # right wheel faster: turning left


def test_blocked_sectors_only_when_clearly_worse():
    sectors = [(-30, 0.95), (0, 0.9), (30, 0.4)]
    assert autopilot.blocked_sectors(sectors) == [True, True, False]
    assert autopilot.blocked_sectors([(-30, 0.9), (0, 0.85)]) == [False, False]  # all alike
    assert autopilot.blocked_sectors([]) == []
    assert autopilot.wrap_deg(190) == -170 and autopilot.wrap_deg(-190) == 170


class Wheels:
    def __init__(self):
        self.log = []

    def __call__(self, left, right):
        self.log.append((left, right))

    @property
    def now(self):
        return self.log[-1] if self.log else (0.0, 0.0)


def make_steering(obstacle=lambda: False):
    t = [0.0]
    wheels = Wheels()
    gate = Gate(lambda: wheels(0.0, 0.0))
    steer = autopilot.Steering(wheels, gate, obstacle, clock=lambda: t[0])
    return steer, wheels, gate, t


def test_steering_stops_forward_for_the_front_sensor_but_lets_it_turn():
    blocked = [False]
    steer, wheels, _, _ = make_steering(lambda: blocked[0])
    steer.set(0.6, 0.4)
    steer.tick()
    assert wheels.now == (0.6, 0.4) and not steer.blocked
    blocked[0] = True
    steer.tick()
    assert wheels.now == (0.0, 0.0) and steer.blocked
    steer.set(-0.6, 0.6)  # turning in place is still allowed
    steer.tick()
    assert wheels.now == (-0.6, 0.6)


def test_steering_watchdog_stops_a_stuck_loop():
    steer, wheels, _, t = make_steering()
    steer.set(0.5, 0.5)
    steer.tick()
    t[0] = autopilot.STEER_WATCHDOG_S + 0.1
    steer.tick()
    assert wheels.now == (0.0, 0.0)
    n = len(wheels.log)
    steer.tick()
    assert len(wheels.log) == n  # idle now: leaves the wheels alone


def test_steering_estimates_yaw_and_stops_a_turn_in_time():
    steer, wheels, _, t = make_steering()
    rate = autopilot.yaw_rate(0.6, -0.6)
    steer.set(0.6, -0.6, until_yaw=rate * 0.5)   # turn right for about half a second
    for i in range(1, 12):
        steer.tick()
        steer.set(0.6, -0.6, until_yaw=rate * 0.5)  # the loop keeps asking
        t[0] = i * 0.05
    assert wheels.now == (0.0, 0.0)
    assert steer.yaw == pytest.approx(rate * 0.5, abs=rate * 0.06)


def test_steering_release_and_closed_gate_stop_the_wheels():
    steer, wheels, gate, _ = make_steering()
    steer.set(0.5, 0.5)
    steer.tick()
    steer.release()
    assert wheels.now == (0.0, 0.0)
    n = len(wheels.log)
    steer.tick()
    assert len(wheels.log) == n  # released: timed moves can use the wheels
    steer.set(0.5, 0.5)
    gate.close()
    steer.tick()
    assert wheels.now == (0.0, 0.0)


def test_steering_thread_ends_with_the_gate():
    wheels = Wheels()
    gate = Gate(lambda: wheels(0.0, 0.0))
    steer = autopilot.Steering(wheels, gate, lambda: False)
    steer.start()
    steer.set(0.5, 0.5)
    time.sleep(0.15)
    assert wheels.now == (0.5, 0.5)
    gate.close()
    steer._thread.join(1)
    assert not steer._thread.is_alive() and wheels.now == (0.0, 0.0)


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

def plan(*legs, **extra):
    return dict({"legs": list(legs), "reasoning": "Cat is close", "plan": "Spin, then dart off"},
                **extra)


def test_run_searches_plays_reports_and_stops():
    robot = FakeRobot(cat_from=0)
    events, thought = [], []

    def think(frame, cats, depth, last):
        thought.append((len(cats), depth is not None, last))
        if len(thought) == 3:
            gate.close()  # Stop pressed while the model was thinking
        return (plan({"go": "zigzag", "speed": "fast", "seconds": 1}), "Cat detector: ...")

    pilot, gate = make(robot, think, events=events)
    pilot.run()  # returns once stopped

    assert len(thought) == 3
    assert thought[0][2] is None
    assert thought[1][2]["plan"] == "Spin, then dart off" and "doing" in thought[1][2]
    assert all(n == 1 and has_depth for n, has_depth, _ in thought)
    kinds = [e["kind"] for e in events]
    assert "cats" in kinds and "depth" in kinds and "steer" in kinds
    spotted = [e for e in events if e["kind"] == "decision" and e.get("by") == "pi"
               and e["text"].startswith("Cat spotted")]
    assert spotted
    ai = [e for e in events if e.get("by") == "ai"]
    assert len(ai) == 2  # the third answer came after Stop and wasn't acted on
    assert ai[0]["text"] == "Zigzag, fast, 1.0 s"
    assert ai[0]["why"] == "Cat is close" and ai[0]["plan"] == "Spin, then dart off"
    assert [m[0] for m in robot.moves] == ["zigzag"]  # the second one was stopped by the gate
    assert all(guarded for *_, guarded in robot.moves)
    assert events[-1]["kind"] == "phase" and events[-1]["text"] == "Stopped"
    assert robot.stops >= 2  # the gate and the run's own final stop
    assert robot.drives[-1] == (0.0, 0.0)
    json.dumps(events)  # all plain data, ready for the phone


def steer_events(answer, n_thinks=3, **kw):
    """Run with one plan and return the steering reports."""
    robot = FakeRobot(cat_from=0)
    events, count = [], [0]

    def think(frame, cats, depth, last):
        count[0] += 1
        if count[0] == n_thinks:
            gate.close()
        return answer, ""

    pilot, gate = make(robot, think, events=events, search=False, **kw)
    pilot.run()
    return [e for e in events if e["kind"] == "steer"], robot


def test_curves_toward_the_cat():
    steers, robot = steer_events(plan({"go": "cat", "speed": "fast", "seconds": 3}))
    s = steers[-1]
    assert s["heading"] > 0 and s["left"] > s["right"] > 0  # Pici is off to the right
    assert s["left"] <= 1.0 and "Toward Pici: curving" in s["text"]
    assert robot.moves == []  # no stop-and-go timed moves, just steering


def test_turns_in_place_for_a_goal_off_to_the_side():
    steers, _ = steer_events(plan({"go": "heading", "heading_deg": -120, "seconds": 3}))
    s = steers[-1]
    assert s["left"] == -autopilot.PIVOT_POWER and s["right"] == autopilot.PIVOT_POWER
    assert "turning in place left" in s["text"]
    steers, _ = steer_events(plan({"go": "away", "seconds": 3}))
    assert "Away from Pici: turning in place" in steers[-1]["text"]


def test_heads_for_open_floor_and_slows_near_things():
    far, _ = steer_events(plan({"go": "open", "speed": "fast", "seconds": 3}),
                          distance_cm=lambda: 200)
    near, _ = steer_events(plan({"go": "open", "speed": "fast", "seconds": 3}),
                           distance_cm=lambda: 25)
    assert far[-1]["heading"] > 0  # the fake depth map is open on the right
    assert near[-1]["left"] < far[-1]["left"]
    stop, _ = steer_events(plan({"go": "open", "seconds": 3}), distance_cm=lambda: 12)
    assert stop[-1]["left"] == stop[-1]["right"] == 0


def test_pause_stands_still_but_keeps_looking():
    steers, robot = steer_events(plan({"go": "pause", "seconds": 3}), n_thinks=4)
    assert steers[-1]["left"] == steers[-1]["right"] == 0
    assert robot.moves == [] and robot.looks >= 4


def test_keeps_driving_while_the_model_thinks():
    robot = FakeRobot(cat_from=0)
    events = []
    answered = threading.Event()

    def think(frame, cats, depth, last):
        if last is None:
            return plan({"go": "cat", "seconds": 3}), ""
        answered.wait(5)  # a slow answer...
        return plan({"go": "cat", "seconds": 3}), ""

    pilot, gate = make(robot, think, events=events, search=False, think_in_background=True)
    t = threading.Thread(target=pilot.run)
    t.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len([e for e in events if e["kind"] == "steer"
                                               and e["left"] > 0]) < 5:
        time.sleep(0.01)
    looks = robot.looks
    time.sleep(0.05)
    assert robot.looks > looks  # ...and the robot keeps looking and steering meanwhile
    answered.set()
    gate.close()
    t.join(5)
    assert not t.is_alive()
    assert len([e for e in events if e.get("by") == "ai"]) >= 1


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
