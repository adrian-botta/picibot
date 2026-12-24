import time

import motors


def test_full_move_returns_true_and_stops():
    assert motors.forward(speed=0.5, duration=0.1) is True
    assert motors.left_motor.state == "stopped"


def test_guard_cuts_forward_short():
    start = time.monotonic()
    calls = []

    def guard():
        calls.append(1)
        return len(calls) >= 3

    assert motors.forward(speed=1.0, duration=3.0, guard=guard) is False
    assert time.monotonic() - start < 0.5
    assert motors.left_motor.state == "stopped"
    assert motors.right_motor.state == "stopped"


def test_guard_already_true_never_drives_long():
    start = time.monotonic()
    assert motors.zigzag(speed=1.0, duration=2.0, guard=lambda: True) is False
    assert time.monotonic() - start < 0.1
    assert motors.left_motor.state == "stopped"


def test_zigzag_uses_speed():
    seen = set()
    real_hold = motors._hold

    def spy(duration, guard=None, stop_at_end=True):
        seen.add((round(motors.left_speed.value, 2), round(motors.right_speed.value, 2)))
        return real_hold(0.0, guard, stop_at_end)

    motors._hold = spy
    try:
        motors.zigzag(speed=0.5, duration=0.05)
    finally:
        motors._hold = real_hold
    assert seen <= {(0.5, 0.2), (0.2, 0.5)}
    assert seen


def test_spin_goes_both_ways(monkeypatch):
    directions = set()
    for choice in (motors.turn_left, motors.turn_right):
        monkeypatch.setattr(motors.random, "choice", lambda options, c=choice: c)
        motors.spin(speed=1.0, duration=0.01)
        directions.add(motors.left_motor.log[-2])  # last motion before stop
    assert directions == {"forward", "backward"}


def test_drive_runs_each_side_on_its_own():
    motors.drive(0.5, -0.3)
    assert motors.left_motor.state == "forward"
    assert motors.right_motor.state == "backward"
    assert motors.left_speed.value == 0.5
    assert round(motors.right_speed.value, 2) == 0.3
    motors.drive(0.0, 0.0)
    assert motors.left_motor.state == "stopped"
    assert motors.right_motor.state == "stopped"
