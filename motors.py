from gpiozero import Motor, PWMOutputDevice
import random
import time

# Left motors (connected in parallel), on the driver's B side: IN3, IN4, ENB
left_motor = Motor(forward=22, backward=23)
left_speed = PWMOutputDevice(13)

# Right motors (connected in parallel), on the driver's A side: IN1, IN2, ENA
right_motor = Motor(forward=17, backward=27)
right_speed = PWMOutputDevice(12)

# How often a guarded move re-checks its guard (seconds)
GUARD_POLL_S = 0.05


def set_speed(speed=1.0):
    """Set motor speed from 0.0 to 1.0"""
    left_speed.value = speed
    right_speed.value = speed


def _hold(duration, guard=None, stop_at_end=True):
    """Keep the current motion going for `duration` seconds.

    If `guard` is given it is called every GUARD_POLL_S seconds; as soon as it
    returns True the motors stop and this returns False (move cut short).
    Returns True if the move ran its full duration.
    """
    end_time = time.monotonic() + duration
    while True:
        if guard is not None and guard():
            stop()
            return False
        remaining = end_time - time.monotonic()
        if remaining <= 0:
            if stop_at_end:
                stop()
            return True
        time.sleep(min(GUARD_POLL_S, remaining))


def forward(speed=1.0, duration=None, guard=None):
    set_speed(speed)
    left_motor.forward()
    right_motor.forward()
    if duration:
        return _hold(duration, guard)


def backward(speed=1.0, duration=None, guard=None):
    set_speed(speed)
    left_motor.backward()
    right_motor.backward()
    if duration:
        return _hold(duration, guard)


def turn_left(speed=0.8, duration=None, guard=None):
    set_speed(speed)
    left_motor.backward()
    right_motor.forward()
    if duration:
        return _hold(duration, guard)


def turn_right(speed=0.8, duration=None, guard=None):
    set_speed(speed)
    left_motor.forward()
    right_motor.backward()
    if duration:
        return _hold(duration, guard)


def spin(speed=1.0, duration=0.5, guard=None):
    """Quick spin in place, in a random direction — good for exciting a cat"""
    turn = random.choice((turn_left, turn_right))
    return turn(speed, duration, guard)


def zigzag(speed=1.0, duration=2.0, guard=None):
    """Erratic zigzag movement. The fast side runs at `speed`, the slow side at 40% of it."""
    slow = speed * 0.4
    left_motor.forward()
    right_motor.forward()
    end_time = time.monotonic() + duration
    fast_left = True
    while True:
        remaining = end_time - time.monotonic()
        if remaining <= 0:
            break
        left_speed.value = speed if fast_left else slow
        right_speed.value = slow if fast_left else speed
        fast_left = not fast_left
        if not _hold(min(0.3, remaining), guard, stop_at_end=False):
            return False
    stop()
    return True


def _run_side(motor, pwm, value):
    pwm.value = min(abs(value), 1.0)
    if value > 0:
        motor.forward()
    elif value < 0:
        motor.backward()
    else:
        motor.stop()


def drive(left, right):
    """Run each side on its own: -1.0 (full back) to 1.0 (full forward), 0 = stop that side.
    Keeps going until the next call (used by the phone remote, remote.py)."""
    _run_side(left_motor, left_speed, left)
    _run_side(right_motor, right_speed, right)


def stop():
    left_motor.stop()
    right_motor.stop()
