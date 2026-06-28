from gpiozero import DistanceSensor

# HC-SR04 wired to GPIO 24 (trigger) and GPIO 25 (echo)
sensor = DistanceSensor(echo=25, trigger=24, max_distance=3)


def get_distance_cm():
    """Returns distance to nearest object in centimeters"""
    try:
        return sensor.distance * 100
    except Exception:
        return 999  # sensor error, assume nothing ahead


def is_obstacle_close(threshold_cm=15):
    """Returns True if something is within threshold_cm"""
    return get_distance_cm() < threshold_cm
