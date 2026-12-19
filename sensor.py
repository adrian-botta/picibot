from gpiozero import DistanceSensor

# HC-SR04 wired to GPIO 24 (trigger) and GPIO 25 (echo)
sensor = DistanceSensor(echo=25, trigger=24, max_distance=3)


def get_distance_cm():
    """Returns distance to nearest object in centimeters, or None if the sensor failed"""
    try:
        return sensor.distance * 100
    except Exception:
        return None  # sensor error: we don't know what's ahead


def is_obstacle_close(threshold_cm=15):
    """Returns True if something is within threshold_cm.

    A failed reading also counts as close: if we can't see, we don't drive forward.
    """
    distance = get_distance_cm()
    return distance is None or distance < threshold_cm
