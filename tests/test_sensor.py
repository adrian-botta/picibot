import sensor


def test_normal_reading():
    sensor.sensor.fail = False
    sensor.sensor.reading = 0.5
    assert sensor.get_distance_cm() == 50
    assert sensor.is_obstacle_close(15) is False
    sensor.sensor.reading = 0.1
    assert sensor.is_obstacle_close(15) is True


def test_failed_reading_counts_as_obstacle():
    sensor.sensor.fail = True
    try:
        assert sensor.get_distance_cm() is None
        assert sensor.is_obstacle_close(15) is True
    finally:
        sensor.sensor.fail = False


def test_lost_echo_counts_as_failure_once_reading_is_stale(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(sensor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(sensor.sensor, "reading", 0.5)
    assert sensor.get_distance_cm() == 50

    monkeypatch.setattr(sensor.sensor, "no_echo", True)
    now[0] += sensor.STALE_S / 2
    assert sensor.get_distance_cm() == 50  # one missed measurement is fine
    now[0] += sensor.STALE_S
    assert sensor.get_distance_cm() is None
    assert sensor.is_obstacle_close(15) is True

    monkeypatch.setattr(sensor.sensor, "no_echo", False)
    assert sensor.get_distance_cm() == 50  # recovers when the echo comes back
