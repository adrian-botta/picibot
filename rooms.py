"""Which room is the robot in, and where is Pici usually found at this time of day?

Taught once with tools/teach_rooms.py: you drive the robot around and it saves photos of each
room in rooms/<room name>/. Photos and the sightings log stay on the Pi (rooms/ is git-ignored)
and nothing here sends anything anywhere.

Each photo gets a cheap fingerprint: a coarse colour histogram (what colours the room has, from
any angle) plus a tiny grey thumbnail (where light and dark things are, from that angle). Good
enough to tell a kitchen from a bedroom; two rooms painted and furnished alike will get mixed
up. When it isn't sure it says so (None) instead of guessing.

Needs only numpy, except for reading and writing the photos (OpenCV, on the Pi).
"""

from datetime import datetime
import os
import re

import numpy as np

COLOR_LEVELS = 6        # per channel, so 6 x 6 x 6 colour bins
THUMB = (12, 16)        # grey thumbnail rows, columns
COLOR_WEIGHT = 0.6      # how much the colours count vs the thumbnail
MIN_MARGIN = 0.02       # best room must beat the runner-up by this much, else "don't know"

HABIT_WINDOW_H = 1.5    # sightings within this many hours of the time of day count
RECHECK_MIN = 15        # a room checked this recently (no cat found) gets a shorter stop
DWELL_RANGE = (0.5, 2.0)


def clean_room_name(name):
    """'Living Room!' -> 'living-room'. Empty if nothing usable is left."""
    return re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")


def _block_mean(gray, rows, cols):
    h, w = gray.shape
    gray = gray[:h - h % rows, :w - w % cols]
    return gray.reshape(rows, gray.shape[0] // rows, cols, gray.shape[1] // cols).mean(axis=(1, 3))


def fingerprint(rgb):
    """(colour histogram summing to 1, unit-length zero-mean thumbnail) for an RGB frame."""
    rgb = np.asarray(rgb)[..., :3]
    q = rgb.astype(np.int32) * COLOR_LEVELS // 256
    idx = (q[..., 0] * COLOR_LEVELS + q[..., 1]) * COLOR_LEVELS + q[..., 2]
    hist = np.bincount(idx.ravel(), minlength=COLOR_LEVELS ** 3).astype(np.float32)
    hist /= hist.sum()
    thumb = _block_mean(rgb.astype(np.float32).mean(axis=2), *THUMB).ravel()
    thumb -= thumb.mean()
    norm = np.linalg.norm(thumb)
    if norm > 1e-6:
        thumb /= norm
    return hist, thumb


def similarity(a, b):
    """0..1, 1 = same fingerprint."""
    colours = float(np.minimum(a[0], b[0]).sum())
    shapes = (float(a[1] @ b[1]) + 1) / 2
    return COLOR_WEIGHT * colours + (1 - COLOR_WEIGHT) * shapes


class RoomModel:
    def __init__(self, examples):
        """examples: {room name: [fingerprint, ...]}"""
        self.examples = {room: fps for room, fps in examples.items() if fps}

    @property
    def names(self):
        return sorted(self.examples)

    @classmethod
    def load(cls, folder="rooms"):
        """Fingerprints of the photos in folder/<room>/*.jpg, or None if no rooms were taught."""
        if not os.path.isdir(folder):
            return None
        import cv2
        examples = {}
        for room in sorted(os.listdir(folder)):
            path = os.path.join(folder, room)
            if not os.path.isdir(path):
                continue
            fps = []
            for name in sorted(os.listdir(path)):
                if name.endswith(".jpg"):
                    bgr = cv2.imread(os.path.join(path, name))
                    if bgr is not None:
                        fps.append(fingerprint(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            examples[room] = fps
        model = cls(examples)
        return model if model.examples else None

    def scores(self, frames):
        """{room: how alike, 0..1}. Each frame is matched to the room's closest photo and the
        matches are averaged, so several frames from a scan give a steadier answer than one."""
        fps = [fingerprint(f) for f in frames]
        return {room: float(np.mean([max(similarity(fp, ex) for ex in examples) for fp in fps]))
                for room, examples in self.examples.items()}

    def guess(self, frames):
        """Name of the room these frames most look like, or None if it can't tell."""
        if not frames:
            return None
        ranked = sorted(self.scores(frames).items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < MIN_MARGIN:
            return None
        return ranked[0][0]


def save_photo(folder, room, rgb, when=None):
    """Save a frame as folder/room/<time>.jpg. Returns the path."""
    import cv2
    path = os.path.join(folder, room)
    os.makedirs(path, exist_ok=True)
    name = (when or datetime.now()).strftime("%Y%m%d-%H%M%S-%f") + ".jpg"
    file = os.path.join(path, name)
    cv2.imwrite(file, cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2BGR))
    return file


def _hours_apart(a, b):
    """Distance between two times of day in hours, across midnight: 23:30 and 00:30 -> 1."""
    d = abs((a.hour + a.minute / 60) - (b.hour + b.minute / 60))
    return min(d, 24 - d)


class Habits:
    """Where Pici has been found (a CSV log: time, room) and which rooms were checked lately."""

    def __init__(self, rooms, path="rooms/sightings.csv"):
        self.rooms = list(rooms)
        self.path = path
        self.sightings = []
        self.last_checked = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    when, _, room = line.strip().partition(",")
                    try:
                        self.sightings.append((datetime.fromisoformat(when), room))
                    except ValueError:
                        pass  # skip a damaged line rather than refuse to start

    def saw_cat(self, room, when):
        room = room or "unknown"
        self.sightings.append((when, room))
        with open(self.path, "a") as f:
            f.write(f"{when.isoformat(timespec='seconds')},{room}\n")

    def checked(self, room, when):
        if room:
            self.last_checked[room] = when

    def likelihood(self, room, when):
        """Share of her sightings around this time of day that were in `room`, smoothed so
        rooms with no sightings yet still get some chance."""
        near = [r for t, r in self.sightings
                if r in self.rooms and _hours_apart(t, when) <= HABIT_WINDOW_H]
        return (near.count(room) + 1) / (len(near) + len(self.rooms))

    def dwell_factor(self, room, when):
        """How much longer (>1) or shorter (<1) than usual to stay at a stop in `room`."""
        if room not in self.rooms:
            return 1.0
        factor = self.likelihood(room, when) * len(self.rooms)  # 1 = as likely as any room
        last = self.last_checked.get(room)
        if last is not None and (when - last).total_seconds() < RECHECK_MIN * 60:
            factor *= 0.5
        return min(max(factor, DWELL_RANGE[0]), DWELL_RANGE[1])
