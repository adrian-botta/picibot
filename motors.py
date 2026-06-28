from gpiozero import Motor, PWMOutputDevice
import time

# Left motors (connected in parallel)
left_motor = Motor(forward=17, backward=27)
left_speed = PWMOutputDevice(12)

# Right motors (connected in parallel)
right_motor = Motor(forward=22, backward=23)
right_speed = PWMOutputDevice(13)


def set_speed(speed=1.0):
    """Set motor speed from 0.0 to 1.0"""
    left_speed.value = speed
    right_speed.value = speed


def forward(speed=1.0, duration=None):
    set_speed(speed)
    left_motor.forward()
    right_motor.forward()
    if duration:
        time.sleep(duration)
        stop()


def backward(speed=1.0, duration=None):
    set_speed(speed)
    left_motor.backward()
    right_motor.backward()
    if duration:
        time.sleep(duration)
        stop()


def turn_left(speed=0.8, duration=None):
    set_speed(speed)
    left_motor.backward()
    right_motor.forward()
    if duration:
        time.sleep(duration)
        stop()


def turn_right(speed=0.8, duration=None):
    set_speed(speed)
    left_motor.forward()
    right_motor.backward()
    if duration:
        time.sleep(duration)
        stop()


def spin(speed=1.0, duration=0.5):
    """Quick spin — good for exciting a cat"""
    turn_left(speed, duration)


def zigzag(speed=1.0, duration=2.0):
    """Erratic zigzag movement"""
    end_time = time.time() + duration
    while time.time() < end_time:
        set_speed(speed)
        left_motor.forward()
        right_motor.forward()
        left_speed.value = 1.0
        right_speed.value = 0.4
        time.sleep(0.3)
        left_speed.value = 0.4
        right_speed.value = 1.0
        time.sleep(0.3)
    stop()


def stop():
    left_motor.stop()
    right_motor.stop()
