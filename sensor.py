from gpiozero import DistanceSensor
import time

# No good measurement for this long means the sensor failed (seconds)
STALE_S = 0.3


class TimedDistanceSensor(DistanceSensor):
    """Remembers when the last good measurement came in.

    gpiozero skips failed measurements and keeps returning the old distance, so
    without this a loose wire would look like a clear path forever.
    """
    last_good = float("-inf")

    def _read(self):
        value = super()._read()
        if value is not None:
            self.last_good = time.monotonic()
        return value


# HC-SR04 wired to GPIO 24 (trigger) and GPIO 25 (echo).
# queue_len: the reading is the median of this many measurements; more adds delay.
# partial: don't block forever waiting for measurements if the sensor is dead.
sensor = TimedDistanceSensor(echo=25, trigger=24, max_distance=3, queue_len=3, partial=True)
time.sleep(STALE_S)  # let the first measurements arrive


def get_distance_cm():
    """Returns distance to nearest object in centimeters, or None if the sensor failed"""
    try:
        distance = sensor.distance * 100
    except Exception:
        return None  # sensor error: we don't know what's ahead
    if time.monotonic() - sensor.last_good > STALE_S:
        return None  # no new measurements: the distance is out of date
    return distance


def is_obstacle_close(threshold_cm=15):
    """Returns True if something is within threshold_cm.

    A failed reading also counts as close: if we can't see, we don't drive forward.
    """
    distance = get_distance_cm()
    return distance is None or distance < threshold_cm
