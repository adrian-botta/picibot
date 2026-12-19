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
