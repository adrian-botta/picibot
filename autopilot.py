"""Automatic mode: the robot drives itself. Used by picibot.py and by the phone remote.

The loop: look for Pici on the Pi (search.py). Once she's in view, play: the vision model
picks where to go, and the Pi steers there itself, curving around what it sees.

  - The model plans, it doesn't steer (docs/architecture-v2.md, Layer 1). It answers with up
    to MAX_LEGS legs, done one after another: toward Pici, away from her, to open floor, in a
    direction it picked from the depth map (say, the gap between two boxes), or a trick in
    place (zigzag, spin, pause). It's asked again in the background at most every
    DECISION_INTERVAL seconds while the robot drives, and a newer plan replaces the old one.
  - The Pi steers (Layer 3). For every depth frame it works out where the current leg's goal
    is now, picks a steering arc toward it that avoids the cluttered parts of the view
    (local_planner.py), and turns that arc into left and right wheel powers. Goals that move
    are re-found each frame: the cat by the cat detector, open floor by the depth map.
  - Steering runs the wheels 20 times a second on its own thread (a software stand-in for
    Layer 4), so they keep turning smoothly between frames. It stops any forward motion the
    moment the front distance sensor says stop (or fails), and stops the wheels if no new
    steering arrives for STEER_WATCHDOG_S.

The robot has no gyro or wheel encoders. It estimates how far it has turned from the wheel
powers it set (search.TURN_DEG_PER_S), which is only good enough for "head 30 degrees right
for 2 s": each new frame and each new plan corrects it.

While it runs it says what it sees, what it decided and why, by calling `report(event)` with a
small dict. The phone remote keeps them in a Thoughts log and shows them live.

Stopping: every motor move goes through a Gate. Closing the gate stops the motors straight
away, cuts short a move in progress within one guard check (50 ms), stops steering within one
tick, and makes the loop's next motor call, look or sleep end the run. A gate never opens
again once closed, and each run gets a new one, so a stopped run can't touch the wheels after
the phone has taken over.

Needs only the standard library (and numpy through search.py), so it can be tested anywhere.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
import random
import threading
import time

import local_planner
from search import (Searcher, TURN_DEG_PER_S, TURN_SPEED, bearing_deg, open_bearing,
                    sector_clutter, side)

MOVES = ("forward", "backward", "turn_left", "turn_right", "spin", "zigzag")

# What a leg of the model's plan can be
GOALS = ("cat", "away", "open", "heading")      # drive there, steering on the Pi
TRICKS = ("zigzag", "spin", "pause")            # done in place
MAX_LEGS = 3

GOAL_WORDS = {"cat": "Toward Pici", "away": "Away from Pici", "open": "To open floor",
              "zigzag": "Zigzag", "spin": "Spin", "pause": "Pause"}

# Steering
STEER_HZ = 20             # how often the wheels and the front sensor are updated while steering
STEER_WATCHDOG_S = 1.0    # stop if the loop hasn't sent new steering for this long
MIN_POWER = 0.25          # below about this the wheels don't turn (same as remote.MIN_SPEED)
PIVOT_POWER = 0.6         # turning in place toward a goal that's far off to one side
STEER_GAIN = 0.75         # how much the inside wheel slows on the sharpest arc (1 = stops)
ARC_SPREAD = 0.9          # steering arcs fan out this fraction of half the camera's view
PIVOT_MARGIN_DEG = 10.0   # turn in place if the goal is this far outside the arcs
AWAY_DEG = 180.0          # "away": head this far round from where Pici was

# A slice of the depth map counts as blocked if it's this cluttered (0..1, 1 = nearest thing
# in view) and clearly more cluttered than the most open slice. The depth scale is relative to
# each frame, so these are first guesses: tune them on real frames. The front distance sensor
# still has the final say.
BLOCKED_CLUTTER = 0.8
BLOCKED_MARGIN = 0.3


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


@dataclass
class Leg:
    """One leg of the model's plan."""
    go: str              # one of GOALS or TRICKS
    heading_deg: float   # for "heading": degrees right (+) or left (-) of where it points
    speed: float         # top wheel power: 0.5 slow, 1.0 fast
    seconds: float


PAUSE_LEG = Leg("pause", 0.0, 0.5, 1.0)


def _number(value, default, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, low), high)


def parse_plan(answer):
    """The vision model's answer -> list of Legs. Anything we don't understand becomes a pause,
    never a move."""
    legs = answer.get("legs") if isinstance(answer, dict) else None
    if not isinstance(legs, list):
        return [PAUSE_LEG]
    plan = []
    for leg in legs[:MAX_LEGS]:
        if not isinstance(leg, dict):
            leg = {}
        go = leg.get("go")
        if go not in GOALS + TRICKS:
            go = "pause"
        plan.append(Leg(go, _number(leg.get("heading_deg"), 0.0, -180.0, 180.0),
                        1.0 if leg.get("speed") == "fast" else 0.5,
                        _number(leg.get("seconds"), 1.0, 0.3, 3.0)))
    return plan or [PAUSE_LEG]


def describe_leg(leg):
    """'Head 20° right, fast, 2.0 s' for the phone and for the model's reminder."""
    if leg.go == "heading":
        words = "Straight ahead" if abs(leg.heading_deg) < 3 else f"Head {side(leg.heading_deg)}"
    else:
        words = GOAL_WORDS[leg.go]
    if leg.go == "pause":
        return f"{words}, {leg.seconds:.1f} s"
    return f"{words}, {'fast' if leg.speed == 1.0 else 'slow'}, {leg.seconds:.1f} s"


def describe_plan(answer):
    """'Toward Pici, slow, 2.0 s, then Spin, fast, 1.0 s'"""
    legs = [describe_leg(leg) for leg in parse_plan(answer)]
    return ", then ".join([legs[0]] + [leg[0].lower() + leg[1:] for leg in legs[1:]])


def wrap_deg(deg):
    """Angle in -180..180."""
    return (deg + 180.0) % 360.0 - 180.0


def yaw_rate(left, right):
    """Rough turning speed (degrees a second, + = right) for these wheel powers, scaled from
    how fast it turns in place at search.TURN_SPEED. No gyro, so it's only an estimate."""
    return TURN_DEG_PER_S * (left - right) / (2 * TURN_SPEED)


def arc_powers(heading_deg, speed, spread_deg):
    """A steering arc (degrees, + = right, within ±spread_deg) at `speed` -> (left, right)
    wheel powers. The outside wheel runs at `speed`, the inside one slower the sharper the arc."""
    steer = min(max(heading_deg / spread_deg, -1.0), 1.0)
    inside = speed * (1 - STEER_GAIN * abs(steer))
    return (speed, inside) if steer >= 0 else (inside, speed)


def blocked_sectors(sectors):
    """sector_clutter's [(heading, clutter), ...] -> [blocked?, ...], left to right."""
    if not sectors:
        return []
    most_open = min(c for _, c in sectors)
    return [c >= BLOCKED_CLUTTER and c - most_open >= BLOCKED_MARGIN for _, c in sectors]


class Steering:
    """Runs the wheels between frames, STEER_HZ times a second, on its own thread.

    The loop calls `set(left, right)` after every frame. Each tick this:
      - stops any forward motion (left + right > 0) while obstacle_ahead() says stop. Turning in
        place and backing up still work, as with the phone's joystick;
      - stops the wheels if no `set` came for STEER_WATCHDOG_S (the loop is stuck);
      - stops a turn once the estimated heading reaches `until_yaw`;
      - keeps an estimate of how far the robot has turned (`yaw`, degrees, + = right).
    `release()` stops the wheels and leaves them alone, so timed moves can use them.
    Once the gate closes it stops the wheels and ends.
    """

    def __init__(self, drive, gate, obstacle_ahead, clock=time.monotonic):
        self._drive = drive
        self._gate = gate
        self._obstacle_ahead = obstacle_ahead
        self._clock = clock
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._thread = None
        self._active = False
        self._want = (0.0, 0.0)
        self._until = None
        self._last_set = float("-inf")
        self._last_tick = None
        self._applied = (0.0, 0.0)
        self.yaw = 0.0
        self.blocked = False      # forward motion refused because of the front sensor
        self.error = None         # an exception that ended the thread

    def start(self):
        self._thread = threading.Thread(target=self._run, name="steering", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while not self._gate.closed and not self._quit.is_set():
                self.tick()
                self._quit.wait(1 / STEER_HZ)
        except Exception as e:
            self.error = e
        finally:
            with self._lock:
                self._active = False
                self._apply(0.0, 0.0)

    def shutdown(self):
        """Stop the wheels and end the thread."""
        self._quit.set()
        if self._thread is not None:
            self._thread.join(2)
        with self._lock:
            self._active = False
            self._apply(0.0, 0.0)

    def set(self, left, right, until_yaw=None):
        with self._lock:
            self._want = tuple(min(max(float(v), -1.0), 1.0) for v in (left, right))
            self._until = until_yaw
            self._last_set = self._clock()
            self._active = True

    def release(self):
        with self._lock:
            self._active = False
            self._apply(0.0, 0.0)

    def _apply(self, left, right):
        """Write the wheel powers. Called with the lock held."""
        self._drive(left, right)
        self._applied = (left, right)
        if self._gate.closed:  # closed while we wrote: make sure the gate's stop wins
            self._drive(0.0, 0.0)
            self._applied = (0.0, 0.0)

    def tick(self):
        with self._lock:
            now = self._clock()
            if self._last_tick is not None:
                self.yaw += yaw_rate(*self._applied) * (now - self._last_tick)
            self._last_tick = now
            if not self._active:
                return
            if self._gate.closed or now - self._last_set > STEER_WATCHDOG_S:
                self._active = False
                self._apply(0.0, 0.0)
                return
            left, right = self._want
            if self._until is not None and (left - right) * (self._until - self.yaw) <= 0:
                left = right = 0.0  # turned far enough
            self.blocked = left + right > 0 and self._obstacle_ahead()
            if self.blocked:
                left = right = 0.0
            if (left, right) != self._applied:
                self._apply(left, right)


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


class _Inline:
    """An executor that runs the call straight away (tests, or no background thinking)."""

    def submit(self, fn, *args):
        f = Future()
        try:
            f.set_result(fn(*args))
        except Exception as e:
            f.set_exception(e)
        return f

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class Autopilot:
    """One run of automatic mode. Everything it touches is passed in, so tests can hand it fakes:

    capture()                  -> camera frame (RGB array)
    find_cats(frame)           -> cat detections, best first (or None: no detector, photo mode)
    depth(frame)               -> raw depth map (or None: no depth model)
    normalize(depth)           -> depth scaled 0..1, 1 = nearest (depth.normalize)
    think(frame, cats, depth, last) -> (answer dict, text the model was told). `last` is the
                                  previous answer this run with "doing" added (what it's doing
                                  now), or None. Runs in the background while the robot drives
    motors                     -> the motors module (timed moves are wrapped in GatedMotors;
                                  steering uses motors.drive)
    obstacle_ahead()           -> True if the front distance sensor says stop (or failed)
    distance_cm()              -> optional: the front sensor in cm (None = no reading), to slow
                                  down near things
    gate                       -> a Gate; closing it ends the run
    report(event)              -> told what it's doing (see Thoughts)
    """

    def __init__(self, capture, find_cats, depth, normalize, think, motors, obstacle_ahead,
                 hfov_deg, gate, report=None, search=True, rooms=None, habits=None,
                 decision_interval=1.0, lost_after_s=20.0, play_depth=True, distance_cm=None,
                 min_frame_s=0.1, think_in_background=True, clock=time.monotonic):
        self.gate = gate
        self.motors = GatedMotors(motors, gate)
        self.report = report or (lambda event: None)
        self.capture = capture
        self.find_cats = find_cats
        self.depth = depth
        self.normalize = normalize
        self.think = think
        self.obstacle_ahead = obstacle_ahead
        self.distance_cm = distance_cm
        self.hfov_deg = hfov_deg
        self.spread_deg = ARC_SPREAD * hfov_deg / 2
        self.decision_interval = decision_interval
        self.lost_after_s = lost_after_s
        self.play_depth = play_depth and depth is not None
        self.min_frame_s = min_frame_s
        self.clock = clock
        self.steering = Steering(motors.drive, gate, obstacle_ahead, clock=clock)
        self.thinker = ThreadPoolExecutor(1, "think") if think_in_background else _Inline()
        self.searcher = None
        if search:
            self.searcher = Searcher(self._capture, self._find_cats, self._depth01, obstacle_ahead,
                                     self.motors, hfov_deg, rooms, habits, sleep=gate.sleep,
                                     clock=clock, report=self.report)
        # The plan being followed, and the vision model call in flight
        self.answer = None        # the model's last answer
        self.legs = []            # what's left of its plan; legs[0] is being done
        self.leg_started = None   # when legs[0] started (None: not yet)
        self.leg_yaw = None       # for a "heading" leg: the estimated yaw it heads for
        self.first_leg_yaw = None  # yaw when the model was asked, for the first leg's heading
        self.cat_yaw = None       # estimated yaw where Pici was last seen
        self.asking = None        # (future, when asked, yaw then, moves_then)
        self.last_ask = float("-inf")
        self.moves = 0            # timed moves so far: yaw estimates from before one are off
        self.was_blocked = False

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

    def _x(self, heading):
        """Where a heading falls across the view, 0..1 (may be outside), for the phone."""
        fx = 0.5 / math.tan(math.radians(self.hfov_deg / 2))
        return round(0.5 + fx * math.tan(math.radians(min(max(heading, -80), 80))), 3)

    def _depth(self, frame):
        """(raw depth, depth 0..1, slices), and tell the phone how open each direction looks."""
        t = self.clock()
        raw = self.depth(frame)
        d01 = self.normalize(raw)
        sectors = sector_clutter(d01, self.hfov_deg)
        heading = open_bearing(d01, self.hfov_deg)
        self.report({"kind": "depth", "seconds": round(self.clock() - t, 2), "log": False,
                     "sectors": [round(c, 2) for _, c in sectors],
                     "open_bearing": round(heading, 1),
                     "open_x": self._x(heading),
                     "text": "Most open floor: " + ("straight ahead" if abs(heading) < 3
                                                    else side(heading))})
        return raw, d01, sectors

    def _depth01(self, frame):
        return self._depth(frame)[1]

    # ── The loop ───────────────────────────────────────────

    def run(self):
        """Drive until the gate closes. Returns normally when stopped; an error is reported,
        then raised."""
        print("🤖 Automatic mode on")
        self.steering.start()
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
            self.steering.shutdown()
            self.thinker.shutdown(wait=False, cancel_futures=True)
            self.motors.stop()

    def _loop(self):
        mode = "search" if self.searcher is not None else "play"
        last_cat = self.clock()
        playing = False
        while True:
            self.gate.check()
            if self.steering.error is not None:
                raise self.steering.error
            # Safety check: back away if an obstacle is too close (or the sensor failed)
            if self.obstacle_ahead():
                print("⚠️  Obstacle detected! Backing up...")
                self.report({"kind": "safety", "text": "Something ahead (or no distance "
                             "reading): backing up, then turning left"})
                self._timed(self.motors.backward, speed=0.5, duration=0.5)
                self._timed(self.motors.turn_left, speed=0.8, duration=0.5)
                continue

            if mode == "search":
                self._forget_plan()
                playing = False
                print("🔎 Looking for the cat (on the Pi, no AI)...")
                self.report({"kind": "phase", "mode": "search", "text": "Looking for Pici",
                             "plan": "Search on the Pi, without the vision model, until the "
                                     "cat detector sees her"})
                self.moves += 1
                self.searcher.search()
                mode, last_cat = "play", self.clock()
                print("🎉 Found her, playing!")
                continue

            if not playing:
                playing = True
                self.report({"kind": "phase", "mode": "play", "text": "Playing with Pici",
                             "plan": "The vision model picks where to go; the Pi steers there "
                                     "from each depth frame"})

            started = self.clock()
            frame = self._capture()
            cats = self._find_cats(frame)
            mode, last_cat = next_mode(mode, bool(cats), last_cat, self.clock(),
                                       self.searcher is not None, self.lost_after_s)
            if mode == "search":
                print("😿 Lost her, searching again")
                self.report({"kind": "decision", "by": "pi", "text": "Lost her: no cat seen for "
                             f"{self.lost_after_s:g} s, searching again"})
                continue
            raw = d01 = sectors = None
            if self.play_depth:
                raw, d01, sectors = self._depth(frame)
            h, w = frame.shape[:2]
            if cats:
                self.cat_yaw = self.steering.yaw + bearing_deg(cats[0].center_x, w, self.hfov_deg)

            self._take_answer()
            self._maybe_ask(frame, cats, raw)
            del frame  # the photo goes no further than here (and the model call, in photo mode)
            self._follow_plan(d01, sectors)
            self.gate.sleep(self.min_frame_s - (self.clock() - started))

    # ── Thinking in the background ─────────────────────────

    def _maybe_ask(self, frame, cats, depth):
        """Ask the vision model for a new plan, unless it's still thinking or was asked less
        than decision_interval ago. The robot keeps driving meanwhile."""
        if self.asking is not None or self.clock() - self.last_ask < self.decision_interval:
            return
        self.last_ask = self.clock()
        last = None
        if self.answer is not None:
            last = dict(self.answer, doing=self._doing_text())
        future = self.thinker.submit(self.think, frame, cats, depth, last)
        self.asking = (future, self.clock(), self.steering.yaw, self.moves)

    def _take_answer(self):
        """If the vision model has answered, follow its new plan."""
        if self.asking is None or not self.asking[0].done():
            return
        future, asked, yaw_then, moves_then = self.asking
        self.asking = None
        answer, told = future.result()  # an error in think() ends the run, as before
        self.gate.check()  # stopped while it was thinking: don't report a plan it won't follow
        if not isinstance(answer, dict):
            answer = {}
        seconds = self.clock() - asked
        self.answer = answer
        self.legs = parse_plan(answer)
        self.leg_started = None
        # The first leg's heading was read off the frame it was asked about: measure it from
        # where the robot pointed then, unless a timed move since has spoilt the estimate
        self.first_leg_yaw = yaw_then if moves_then == self.moves else None
        print(f"  💬 {describe_plan(answer)}: {answer.get('reasoning', '?')} ({seconds:.1f}s)")
        self.report({"kind": "decision", "by": "ai", "text": describe_plan(answer),
                     "why": _short(answer.get("reasoning")), "plan": _short(answer.get("plan")),
                     "told": _short(told, 400), "seconds": round(seconds, 1)})

    def _forget_plan(self):
        self.steering.release()
        self.legs = []
        self.leg_started = None
        self.cat_yaw = None
        if self.asking is not None:
            self.asking[0].cancel()
            self.asking = None  # an answer about a scene we've left behind
        self.last_ask = float("-inf")

    # ── Following the plan ─────────────────────────────────

    def _timed(self, move, **kw):
        """A timed move (tricks, backing away). Steering lets go of the wheels first, and the
        yaw estimate is no good afterwards."""
        self.steering.release()
        self.moves += 1
        self.cat_yaw = None
        self.leg_yaw = None if self.leg_yaw is None else self.steering.yaw
        return move(**kw)

    def _doing_text(self):
        if not self.legs:
            return "standing still, waiting for a plan"
        left = ""
        if self.leg_started is not None:
            remaining = self.legs[0].seconds - (self.clock() - self.leg_started)
            left = f", {max(remaining, 0):.1f} s left"
        return f"{describe_leg(self.legs[0])}{left} ({len(self.legs) - 1} more legs after it)"

    def _follow_plan(self, d01, sectors):
        """Do the current leg for one frame: steer toward its goal, or do its trick."""
        while self.legs:
            leg = self.legs[0]
            if self.leg_started is None:
                self.leg_started = self.clock()
                if leg.go == "heading":
                    base = self.first_leg_yaw
                    self.leg_yaw = (self.steering.yaw if base is None else base) + leg.heading_deg
                self.first_leg_yaw = None  # later legs head from where they start
            if self.clock() - self.leg_started < leg.seconds:
                break
            self.legs.pop(0)
            self.leg_started = None
        if not self.legs:
            self.steering.set(0.0, 0.0)
            self._steer_report(0.0, 0.0, 0.0, "Standing still, waiting for the next plan")
            return
        leg = self.legs[0]
        if leg.go == "pause":  # stand still, but keep looking (and keep track of Pici)
            self.steering.set(0.0, 0.0)
            self._steer_report(0.0, 0.0, 0.0, describe_leg(leg))
        elif leg.go in TRICKS:
            self._trick(leg)
        else:
            self._steer(leg, d01, sectors)

    def _trick(self, leg):
        """Spin or zigzag, as a timed move like before. Zigzag drives forward, so the front
        sensor can cut it short."""
        self._steer_report(0.0, 0.0, 0.0, describe_leg(leg))
        print(f"  🎪 {describe_leg(leg)}")
        guard = self.obstacle_ahead if leg.go == "zigzag" else None
        done = self._timed(getattr(self.motors, leg.go), speed=leg.speed, duration=leg.seconds,
                           guard=guard)
        if done is False:
            self.report({"kind": "safety", "text": "Zigzag cut short: something ahead"})
        self.legs.pop(0)
        self.leg_started = None

    def _goal_bearing(self, leg, d01):
        """Where the leg's goal is now, degrees from where the robot points (+ = right), and
        whether that's really the goal (False: not known, so the most open way instead)."""
        yaw = self.steering.yaw
        if leg.go in ("cat", "away") and self.cat_yaw is not None:
            return wrap_deg(self.cat_yaw + (AWAY_DEG if leg.go == "away" else 0) - yaw), True
        if leg.go == "heading" and self.leg_yaw is not None:
            return wrap_deg(self.leg_yaw - yaw), True
        if d01 is not None:
            return open_bearing(d01, self.hfov_deg), leg.go == "open"
        return 0.0, leg.go == "open"

    def _steer(self, leg, d01, sectors):
        target, known = self._goal_bearing(leg, d01)
        words = describe_leg(leg).split(",")[0]
        if not known:
            words += " (not in view: heading for open floor)"
        if abs(target) > self.spread_deg + PIVOT_MARGIN_DEG:
            self._pivot(target, f"{words}: turning in place {'right' if target > 0 else 'left'}")
            return
        nearest = self.distance_cm() if self.distance_cm is not None else None
        cmd = local_planner.choose(target, blocked_sectors(sectors or []), fov_deg=self.hfov_deg,
                                   n_arcs=7, spread_deg=self.spread_deg, max_speed=1.0,
                                   nearest_cm=nearest)
        if cmd is None:  # every way ahead looks blocked: turn in place to look elsewhere
            turn = math.copysign(90.0, target or random.choice((-1, 1)))
            self._pivot(turn, f"{words}: everything ahead looks blocked, turning in place")
            return
        if cmd.target_speed <= 0:
            self.steering.set(0.0, 0.0)
            self._steer_report(0.0, 0.0, cmd.target_heading_deg, f"{words}: stopped, too close")
            return
        speed = MIN_POWER + (leg.speed - MIN_POWER) * cmd.target_speed
        left, right = arc_powers(cmd.target_heading_deg, speed, self.spread_deg)
        self.steering.set(left, right)
        h = cmd.target_heading_deg
        self._steer_report(left, right, h, f"{words}: " + ("straight on" if abs(h) < 3 else
                                                            f"curving {side(h)}"))
        if self.steering.blocked and not self.was_blocked:
            self.report({"kind": "safety", "text": "Stopped driving forward: something ahead"})
        self.was_blocked = self.steering.blocked

    def _pivot(self, target, text):
        """Turn in place toward `target` degrees, stopping once it's well inside the arcs."""
        sign = 1 if target > 0 else -1
        until = self.steering.yaw + target - sign * self.spread_deg / 2
        self.steering.set(sign * PIVOT_POWER, -sign * PIVOT_POWER, until_yaw=until)
        self._steer_report(sign * PIVOT_POWER, -sign * PIVOT_POWER, target, text)

    def _steer_report(self, left, right, heading, text):
        self.report({"kind": "steer", "log": False, "left": round(left, 2),
                     "right": round(right, 2), "heading": round(heading, 1),
                     "x": self._x(heading), "text": text})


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
