"""Find Pici: a search mode that runs on the Pi alone, with no cloud call.

The robot has no map, no wheel encoders and no gyro, so it doesn't try to know where it is.
It drives toward the most open part of the depth map (which tends to lead down hallways and
through doorways into other rooms), and every 20 to 30 seconds it stops to:
  1. scan: turn a full circle in steps, running the cat detector in each direction,
  2. jiggle in place to make some noise,
  3. wait and watch: cats often come to see what the noise was.
It returns as soon as the cat detector sees her, and picibot.py hands over to the play rules.

Turns are timed, not measured (TURN_DEG_PER_S, check it with `t` in tools/teach_rooms.py), so
"a full circle" and "30° to the right" are rough. Nothing here relies on the heading being
exact: every driving step looks again before choosing where to go.

If rooms were taught (rooms.py, tools/teach_rooms.py) it also guesses which room each stop is
in, logs where Pici turns up, and stays longer where she's usually found at this time of day
and less in rooms it has just checked. It can't drive to a chosen room: it has no map. Without
taught rooms it does the same search everywhere.

Needs only numpy, so it can be tested anywhere.
"""

from datetime import datetime
import math
import random
import time

import numpy as np

LEG_S = (20.0, 30.0)    # drive this long (random in range) between stops
STEP_S = 1.0            # each driving step: look, turn toward open space, drive this long
DRIVE_SPEED = 0.5
TURN_SPEED = 0.8
TURN_DEG_PER_S = 200.0  # how fast it turns at TURN_SPEED. Guess: check it on your floor
MIN_TURN_DEG = 8.0      # don't bother turning less than this
SCAN_OVERLAP = 0.8      # each scan step turns this fraction of the camera's view
SETTLE_S = 0.3          # let the robot stop rocking before a scan frame
JIGGLE_S = 10.0         # make noise this long at each stop...
WIGGLE_S = 0.15         # ...in left-right wiggles this long each
WAIT_S = 20.0           # then sit still and watch this long
LOOK_EVERY_S = 0.5      # how often to run the cat detector while waiting

# Which part of the depth map counts as "the way ahead": a band across the middle of the
# image, above the floor right in front of the robot and below the ceiling.
BAND = (0.25, 0.65)     # top and bottom of the band, as fractions of the image height
N_SECTORS = 7           # the band is split into this many slices, left to right
CENTER_BIAS = 0.1       # small preference for straight ahead, so it doesn't weave


def bearing_deg(u, frame_w, hfov_deg):
    """Horizontal angle to pixel column u, + = right. Same as cat_detector.bearing_deg
    (repeated here so this module needs only numpy)."""
    fx = (frame_w / 2) / math.tan(math.radians(hfov_deg / 2))
    return math.degrees(math.atan2(u - frame_w / 2, fx))


def sector_clutter(depth01, hfov_deg, n_sectors=N_SECTORS):
    """The way ahead in slices, left to right: [(heading in degrees, clutter 0..1), ...].

    depth01: normalised depth, 1 = nearest (depth.normalize). A slice's clutter is the 90th
    percentile nearness of its pixels, so a chair leg in it counts even if most of it is clear.
    """
    h, w = depth01.shape
    band = depth01[int(h * BAND[0]):int(h * BAND[1])]
    edges = np.linspace(0, w, n_sectors + 1).astype(int)
    return [(bearing_deg((edges[i] + edges[i + 1]) / 2, w, hfov_deg),
             float(np.percentile(band[:, edges[i]:edges[i + 1]], 90)))
            for i in range(n_sectors)]


def open_bearing(depth01, hfov_deg, n_sectors=N_SECTORS):
    """Heading (degrees, + = right) of the most open part of the view.

    The depth scale is relative to each frame, so this finds the most open direction in view,
    not whether it's open enough to drive: the front distance sensor still decides that.
    """
    sectors = sector_clutter(depth01, hfov_deg, n_sectors)
    return min(sectors, key=lambda s: s[1] + CENTER_BIAS * abs(s[0]) / (hfov_deg / 2))[0]


def side(deg):
    """12.3 -> '12° right', -40 -> '40° left'"""
    return f"{abs(deg):.0f}° {'right' if deg > 0 else 'left'}"


def turn_by(motors, deg):
    """Turn in place by roughly `deg` degrees (+ = right), by time."""
    if abs(deg) < MIN_TURN_DEG:
        return
    turn = motors.turn_right if deg > 0 else motors.turn_left
    turn(speed=TURN_SPEED, duration=abs(deg) / TURN_DEG_PER_S)


def scan_steps(hfov_deg):
    """How many frames make a full circle with some overlap between neighbours."""
    return math.ceil(360 / (hfov_deg * SCAN_OVERLAP))


class Searcher:
    """Drives around looking for the cat. Everything it touches is passed in, so tests can
    hand it fakes:

    capture()            -> camera frame (RGB array)
    find_cats(frame)     -> list of detections, best first (cat_detector.CatDetector.detect)
    depth01(frame)       -> normalised depth map, 1 = nearest, same size as the frame
    obstacle_ahead()     -> True if the front distance sensor says stop (or failed)
    motors               -> the motors module (forward, backward, turn_left, turn_right, stop)
    rooms, habits        -> rooms.RoomModel and rooms.Habits, or None if no rooms were taught
    report(event)        -> optional: told what it's doing and why, as a dict (the phone
                            remote shows these; see autopilot.Thoughts)
    """

    def __init__(self, capture, find_cats, depth01, obstacle_ahead, motors, hfov_deg,
                 rooms=None, habits=None, sleep=time.sleep, clock=time.monotonic,
                 now=datetime.now, report=None):
        self.capture = capture
        self.find_cats = find_cats
        self.depth01 = depth01
        self.obstacle_ahead = obstacle_ahead
        self.motors = motors
        self.hfov_deg = hfov_deg
        self.rooms = rooms
        self.habits = habits
        self.sleep = sleep
        self.clock = clock
        self.now = now
        self.report = report or (lambda event: None)
        self.room = None  # room guessed at the last stop

    def _phase(self, step, plan=None, log=True):
        self.report({"kind": "phase", "mode": "search", "text": step, "plan": plan, "log": log})

    def _decide(self, text, log=False):
        self.report({"kind": "decision", "by": "pi", "text": text, "log": log})

    def search(self):
        """Search until the cat detector sees her. Returns (frame, detections)."""
        while True:
            found = self.drive_leg() or self.stop_and_look()
            if found:
                return found

    def _look(self):
        frame = self.capture()
        return frame, self.find_cats(frame)

    def _found(self, frame, cats, frames=None):
        self.motors.stop()
        room = self.room
        if self.rooms is not None:
            room = self.rooms.guess(frames or [frame]) or room
        print(f"  🐈 Cat spotted{' in the ' + room if room else ''}!")
        self._decide(f"Cat spotted{' in the ' + room if room else ''}! Stopping to play", log=True)
        if self.habits is not None:
            self.habits.saw_cat(room, self.now())
        return frame, cats

    def drive_leg(self):
        """Head for open space for LEG_S seconds, watching for the cat at every step."""
        print("  🔎 Exploring...")
        self.room = None
        leg = random.uniform(*LEG_S)
        self._phase("Exploring", f"Head for open floor for {leg:.0f} s, then stop, look all "
                                 "around, jiggle and wait")
        end = self.clock() + leg
        while self.clock() < end:
            frame, cats = self._look()
            if cats:
                return self._found(frame, cats)
            if self.obstacle_ahead():
                print("  ⚠️  Obstacle ahead, backing up")
                turn = random.choice((-90, 90))
                self.report({"kind": "safety", "text": "Something ahead (or no distance reading): "
                             f"backing up, then turning {side(turn)}"})
                self.motors.backward(speed=0.5, duration=0.5)
                turn_by(self.motors, turn)
                continue
            heading = open_bearing(self.depth01(frame), self.hfov_deg)
            self._decide(("Straight ahead" if abs(heading) < MIN_TURN_DEG else
                          f"Turn {side(heading)}") + f" toward the most open floor, "
                         f"then drive {STEP_S:g} s")
            turn_by(self.motors, heading)
            self.motors.forward(speed=DRIVE_SPEED, duration=STEP_S, guard=self.obstacle_ahead)
        self.motors.stop()
        return None

    def stop_and_look(self):
        """Scan a full circle, then jiggle and wait. Longer where she's likely to be."""
        frames = []
        found = self.scan(frames)
        if found:
            return found
        factor = 1.0
        if self.rooms is not None:
            self.room = self.rooms.guess(frames)
        if self.habits is not None:
            factor = self.habits.dwell_factor(self.room, self.now())
            self.habits.checked(self.room, self.now())
        print(f"  📍 Stop{' in the ' + self.room if self.room else ''}: "
              f"jiggle {JIGGLE_S * factor:.0f}s, wait {WAIT_S * factor:.0f}s")
        why = ""
        if factor > 1:
            why = " (longer: she's often here at this time)"
        elif factor < 1:
            why = " (shorter: checked recently, or she's rarely here now)"
        self._phase(f"Searching here{' in the ' + self.room if self.room else ''}",
                    f"Jiggle {JIGGLE_S * factor:.0f} s to make some noise, then sit still and "
                    f"watch for {WAIT_S * factor:.0f} s{why}")
        return self.jiggle(JIGGLE_S * factor) or self.wait(WAIT_S * factor)

    def scan(self, frames):
        """Turn a full circle in steps, looking for the cat at each. Frames go into `frames`."""
        n = scan_steps(self.hfov_deg)
        direction = random.choice((-1, 1))
        self._phase("Looking all around", f"{n} looks in a full circle, turning "
                                          f"{'right' if direction > 0 else 'left'}")
        for i in range(n):
            self._phase(f"Looking all around, {i + 1} of {n}", log=False)
            if i:
                turn_by(self.motors, direction * 360 / n)
                self.sleep(SETTLE_S)
            frame, cats = self._look()
            frames.append(frame)
            if cats:
                return self._found(frame, cats, frames)
        return None

    def jiggle(self, seconds):
        """Wiggle left and right in place (no driving forward), looking between wiggles."""
        self._phase("Jiggling to make some noise", log=False)
        end = self.clock() + seconds
        while self.clock() < end:
            self.motors.turn_left(speed=TURN_SPEED, duration=WIGGLE_S)
            self.motors.turn_right(speed=TURN_SPEED, duration=WIGGLE_S)
            frame, cats = self._look()
            if cats:
                return self._found(frame, cats)
        self.motors.stop()
        return None

    def wait(self, seconds):
        """Sit still and watch."""
        self._phase("Sitting still, watching for her", log=False)
        end = self.clock() + seconds
        while self.clock() < end:
            frame, cats = self._look()
            if cats:
                return self._found(frame, cats)
            self.sleep(LOOK_EVERY_S)
        return None
