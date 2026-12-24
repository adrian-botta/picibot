"""Automatic mode: the robot drives itself. Used by picibot.py and by the phone remote.

The loop: look for Pici on the Pi (search.py). Once she's in view, every DECISION_INTERVAL
seconds ask the vision model what to do and do it. When she's been gone LOST_AFTER_S, search
again. picibot.py builds it from the real camera, models and motors (picibot.make_autopilot).

While it runs it says what it sees, what it decided and why, by calling `report(event)` with a
small dict. The phone remote keeps them in a Thoughts log and shows them live.

Stopping: every motor move goes through a Gate. Closing the gate stops the motors straight
away, cuts short a move in progress within one guard check (50 ms), and makes the loop's next
motor call, look or sleep end the run. A gate never opens again once closed, and each run gets
a new one, so a stopped run can't touch the wheels after the phone has taken over.

Needs only the standard library (and numpy through search.py), so it can be tested anywhere.
"""

from collections import deque
import math
import threading
import time

from search import Searcher, bearing_deg, open_bearing, sector_clutter, side

MOVES = ("forward", "backward", "turn_left", "turn_right", "spin", "zigzag")

# Moves that drive toward what's in front, so the front distance sensor can cut them short
GUARDED_ACTIONS = {"forward", "zigzag"}

ACTION_WORDS = {"forward": "Drive forward", "backward": "Back up", "turn_left": "Turn left",
                "turn_right": "Turn right", "spin": "Spin", "zigzag": "Zigzag", "pause": "Pause"}


class Stopped(Exception):
    """Raised inside the loop once its gate is closed."""


class Gate:
    """Lets one run of automatic mode use the motors until it's closed. `stop()` stops them."""

    def __init__(self, stop):
        self._stop = stop
        self._closed = threading.Event()

    @property
    def closed(self):
        return self._closed.is_set()

    def close(self):
        """Stop the motors and end the run. Returns True if it was still open."""
        was_open = not self._closed.is_set()
        self._closed.set()
        self._stop()
        return was_open

    def check(self):
        if self._closed.is_set():
            raise Stopped()

    def sleep(self, seconds):
        """Sleep, but wake up and end the run as soon as the gate closes."""
        if self._closed.wait(max(seconds, 0)):
            raise Stopped()


class GatedMotors:
    """The motors module as automatic mode sees it. Every move takes a duration (nothing is
    left running) and is cut short the moment the gate closes."""

    def __init__(self, motors, gate):
        self._motors = motors
        self._gate = gate

    def __getattr__(self, name):
        if name not in MOVES:
            raise AttributeError(name)
        fn = getattr(self._motors, name)
        gate = self._gate

        def move(speed, duration, guard=None):
            gate.check()
            if guard is None:
                stop_if = lambda: gate.closed  # noqa: E731
            else:
                stop_if = lambda: gate.closed or guard()  # noqa: E731
            done = fn(speed=speed, duration=duration, guard=stop_if)
            gate.check()
            return done
        return move

    def stop(self):
        self._motors.stop()


class Thoughts:
    """What automatic mode is doing, for the phone: the latest event of each kind, and a short
    log of the ones worth keeping. Safe to use from several threads."""

    def __init__(self, keep=40, clock=time.time):
        self._lock = threading.Lock()
        self._log = deque(maxlen=keep)
        self._latest = {}
        self._seq = 0
        self._clock = clock

    def __call__(self, event):
        event = dict(event)
        keep = event.pop("log", True)
        with self._lock:
            self._seq += 1
            event["seq"] = self._seq
            event["t"] = round(self._clock(), 2)
            self._latest[event["kind"]] = event
            if keep:
                self._log.append(event)

    def clear_now(self):
        """Forget the latest events (at the start of a run), but keep the log."""
        with self._lock:
            self._latest = {}

    def now(self):
        with self._lock:
            return dict(self._latest)

    def since(self, seq):
        """Log entries newer than `seq`, oldest first."""
        with self._lock:
            return [e for e in self._log if e["seq"] > seq]


def parse_action(action_dict):
    """The vision model's answer -> (action, speed, duration). Anything we don't understand
    becomes a pause, never a move."""
    if not isinstance(action_dict, dict):
        action_dict = {}
    name = action_dict.get("action", "pause")
    if name not in MOVES:
        name = "pause"
    speed = 1.0 if action_dict.get("speed") == "fast" else 0.5
    try:
        duration = min(max(float(action_dict.get("duration", 1.0)), 0.3), 3.0)
    except (TypeError, ValueError):
        duration = 1.0
    if not math.isfinite(duration):
        duration = 1.0
    return name, speed, duration


def execute_action(action_dict, actions, guard, sleep, stop):
    """Do one move from the vision model's answer. `actions` maps names to motor moves.
    Returns (action actually done, completed): completed is False if the guard cut it short."""
    name, speed, duration = parse_action(action_dict)
    asked = action_dict.get("action") if isinstance(action_dict, dict) else None
    if name == "pause":
        if asked not in (None, "pause"):
            print(f"  ❓ Unknown action {asked!r}, pausing instead")
        print(f"  ⏸  Pausing for {duration:.1f}s")
        stop()
        sleep(duration)
        return "pause", True
    print(f"  🚗 {name} (speed={speed}, duration={duration:.1f}s)")
    completed = actions[name](speed=speed, duration=duration,
                              guard=guard if name in GUARDED_ACTIONS else None)
    if completed is False:
        print("  ⚠️  Obstacle ahead, move cut short")
    return name, completed is not False


def next_mode(mode, cat_seen, last_cat, now, search, lost_after_s):
    """Play while the cat is around; back to searching once she's been gone lost_after_s.
    Returns (mode, last time the cat was seen)."""
    if cat_seen:
        return "play", now
    if search and mode == "play" and now - last_cat > lost_after_s:
        return "search", last_cat
    return mode, last_cat


def _short(value, limit=200):
    return str(value)[:limit] if value is not None else None


def describe_decision(action_dict):
    """'Zigzag, fast, for 2.0 s' for the phone."""
    name, speed, duration = parse_action(action_dict)
    if name == "pause":
        return f"Pause for {duration:.1f} s"
    return f"{ACTION_WORDS[name]}, {'fast' if speed == 1.0 else 'slow'}, for {duration:.1f} s"


class Autopilot:
    """One run of automatic mode. Everything it touches is passed in, so tests can hand it fakes:

    capture()                  -> camera frame (RGB array)
    find_cats(frame)           -> cat detections, best first (or None: no detector, photo mode)
    depth(frame)               -> raw depth map (or None: no depth model)
    normalize(depth)           -> depth scaled 0..1, 1 = nearest (depth.normalize)
    think(frame, cats, depth, last) -> (action dict, text the model was told). `last` is the
                                  previous answer this run, or None
    motors                     -> the motors module (it's wrapped in GatedMotors here)
    obstacle_ahead()           -> True if the front distance sensor says stop (or failed)
    gate                       -> a Gate; closing it ends the run
    report(event)              -> told what it's doing (see Thoughts)
    """

    def __init__(self, capture, find_cats, depth, normalize, think, motors, obstacle_ahead,
                 hfov_deg, gate, report=None, search=True, rooms=None, habits=None,
                 decision_interval=3.0, lost_after_s=20.0, play_depth=True,
                 clock=time.monotonic):
        self.gate = gate
        self.motors = GatedMotors(motors, gate)
        self.report = report or (lambda event: None)
        self.capture = capture
        self.find_cats = find_cats
        self.depth = depth
        self.normalize = normalize
        self.think = think
        self.obstacle_ahead = obstacle_ahead
        self.hfov_deg = hfov_deg
        self.decision_interval = decision_interval
        self.lost_after_s = lost_after_s
        self.play_depth = play_depth and depth is not None
        self.clock = clock
        self.searcher = None
        if search:
            self.searcher = Searcher(self._capture, self._find_cats, self._depth01, obstacle_ahead,
                                     self.motors, hfov_deg, rooms, habits, sleep=gate.sleep,
                                     clock=clock, report=self.report)
        self.actions = {name: getattr(self.motors, name) for name in MOVES}

    # ── Looking, with reports ──────────────────────────────

    def _capture(self):
        self.gate.check()
        return self.capture()

    def _find_cats(self, frame):
        if self.find_cats is None:
            return None
        t = self.clock()
        cats = self.find_cats(frame)
        h, w = frame.shape[:2]
        self.report({"kind": "cats", "cats": [self._cat_info(c, w, h) for c in cats or []],
                     "seconds": round(self.clock() - t, 2), "log": False})
        return cats

    def _cat_info(self, cat, w, h):
        """A detection as plain numbers for the phone: where it is, how big, how sure."""
        bearing = bearing_deg(cat.center_x, w, self.hfov_deg)
        return {"bearing": round(bearing, 1),
                "fill": round(cat.area_fraction(w, h), 3),
                "score": round(cat.score, 2),
                "box": [round(cat.x1 / w, 3), round(cat.y1 / h, 3),
                        round(cat.x2 / w, 3), round(cat.y2 / h, 3)],
                "text": f"Cat {'straight ahead' if abs(bearing) < 3 else side(bearing)}, "
                        f"fills {cat.area_fraction(w, h) * 100:.0f}% of the view "
                        f"(sure: {cat.score:.2f})"}

    def _depth(self, frame):
        """(raw depth, depth 0..1), and tell the phone how open each direction looks."""
        t = self.clock()
        raw = self.depth(frame)
        d01 = self.normalize(raw)
        sectors = sector_clutter(d01, self.hfov_deg)
        heading = open_bearing(d01, self.hfov_deg)
        fx = 0.5 / math.tan(math.radians(self.hfov_deg / 2))
        self.report({"kind": "depth", "seconds": round(self.clock() - t, 2), "log": False,
                     "sectors": [round(c, 2) for _, c in sectors],
                     "open_bearing": round(heading, 1),
                     "open_x": round(0.5 + fx * math.tan(math.radians(heading)), 3),
                     "text": "Most open floor: " + ("straight ahead" if abs(heading) < 3
                                                    else side(heading))})
        return raw, d01

    def _depth01(self, frame):
        return self._depth(frame)[1]

    # ── The loop ───────────────────────────────────────────

    def run(self):
        """Drive until the gate closes. Returns normally when stopped; an error is reported,
        then raised."""
        print("🤖 Automatic mode on")
        try:
            self._loop()
        except Stopped:
            print("🛑 Automatic mode stopped")
            self.report({"kind": "phase", "mode": "off", "text": "Stopped", "plan": None})
        except Exception as e:
            self.report({"kind": "error", "text": f"Automatic mode hit an error and stopped: "
                                                  f"{type(e).__name__}: {_short(e, 150)}"})
            raise
        finally:
            self.motors.stop()

    def _loop(self):
        mode = "search" if self.searcher is not None else "play"
        last_cat = self.clock()
        last_decision = float("-inf")
        last_answer = None
        while True:
            self.gate.check()
            # Safety check: back away if an obstacle is too close (or the sensor failed)
            if self.obstacle_ahead():
                print("⚠️  Obstacle detected! Backing up...")
                self.report({"kind": "safety", "text": "Something ahead (or no distance "
                             "reading): backing up, then turning left"})
                self.motors.backward(speed=0.5, duration=0.5)
                self.motors.turn_left(speed=0.8, duration=0.5)
                continue

            if mode == "search":
                print("🔎 Looking for the cat (on the Pi, no AI)...")
                self.report({"kind": "phase", "mode": "search", "text": "Looking for Pici",
                             "plan": "Search on the Pi, without the vision model, until the "
                                     "cat detector sees her"})
                self.searcher.search()
                mode, last_cat = "play", self.clock()
                print("🎉 Found her, playing!")
                continue

            # Don't decide more often than decision_interval
            self.gate.sleep(self.decision_interval - (self.clock() - last_decision))
            last_decision = self.clock()

            print("📷 Capturing frame...")
            frame = self._capture()
            cats = self._find_cats(frame)
            mode, last_cat = next_mode(mode, bool(cats), last_cat, self.clock(),
                                       self.searcher is not None, self.lost_after_s)
            if mode == "search":
                print("😿 Lost her, searching again")
                self.report({"kind": "decision", "by": "pi", "text": "Lost her: no cat seen for "
                             f"{self.lost_after_s:g} s, searching again"})
                continue
            depth = self._depth(frame)[0] if self.play_depth else None

            self.report({"kind": "phase", "mode": "play", "text": "Playing with Pici",
                         "plan": "Asking the vision model for the next move"})
            t = self.clock()
            answer, told = self.think(frame, cats, depth, last_answer)
            seconds = self.clock() - t
            del frame  # the photo goes no further than here
            if not isinstance(answer, dict):
                answer = {}
            last_answer = answer
            self.gate.check()  # stopped while it was thinking: don't report a move it won't make
            print(f"  💬 {answer.get('reasoning', '?')} ({seconds:.1f}s)")
            self.report({"kind": "decision", "by": "ai", "text": describe_decision(answer),
                         "why": _short(answer.get("reasoning")), "plan": _short(answer.get("plan")),
                         "told": _short(told, 400), "seconds": round(seconds, 1)})
            done, completed = execute_action(answer, self.actions, self.obstacle_ahead,
                                             self.gate.sleep, self.motors.stop)
            if not completed:
                self.report({"kind": "safety", "text": f"{ACTION_WORDS[done]} cut short: "
                                                       "something ahead"})


class Runner:
    """Runs automatic mode on its own thread, one run at a time, for the phone remote.

    make(gate, report) builds an Autopilot for one run. stop_motors() stops the wheels.
    """

    def __init__(self, make, stop_motors, report):
        self.make = make
        self.stop_motors = stop_motors
        self.report = report
        self._thread = None
        self._gate = None

    @property
    def running(self):
        """True until the run's thread has ended, including while it's stopping."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def stopping(self):
        return self.running and self._gate.closed

    def start(self):
        """Start a run. Returns False if one is still going (or stopping)."""
        if self.running:
            return False
        self._gate = Gate(self.stop_motors)
        pilot = self.make(self._gate, self.report)
        self._thread = threading.Thread(target=self._run, args=(pilot,), name="autopilot",
                                        daemon=True)
        self._thread.start()
        return True

    def _run(self, pilot):
        try:
            pilot.run()
        except Exception as e:  # already reported to the phone; keep the server going
            print(f"Automatic mode error: {type(e).__name__}: {e}")

    def stop(self):
        """Stop the wheels and end the run. Returns True if a run was going."""
        return self._gate is not None and self._gate.close() and self.running

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)
