"""Teach the robot your rooms: drive it around from the keyboard over SSH and take photos.

    python tools/teach_rooms.py

Keys (no Enter needed):
    w / s     drive forward / back a little       a / d   turn left / right a little
    n         start a new room (type its name)    p       take a photo
    o         look around: turn a full circle, taking a photo at each step
    t         turn test: one full circle by time, to check TURN_DEG_PER_S in search.py
    q         quit

In each room, drive to a couple of different spots and press `o` at each, so it has photos
from every side (8 to 15 per room is plenty). Photos go to rooms/<room>/ on the Pi and never
leave it. Delete a room's folder to forget it; run this again to add rooms or photos.

Turn test: put a piece of tape on the floor under the robot's nose and press `t`. If it stops
short of a full circle, raise TURN_DEG_PER_S; if it goes past, lower it. Do it on the floor it
will search on (carpet turns slower than wood), with charged batteries.
"""
import os
import sys
import termios
import time
import tty

from libcamera import Transform
from picamera2 import Picamera2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import motors  # noqa: E402
import picibot  # noqa: E402  (importing is safe: hardware starts in setup())
import search  # noqa: E402
from rooms import clean_room_name, save_photo  # noqa: E402

# key -> (motors function name, speed, seconds)
MOVES = {
    "w": ("forward", 0.5, 0.4),
    "s": ("backward", 0.5, 0.3),
    "a": ("turn_left", search.TURN_SPEED, 0.15),
    "d": ("turn_right", search.TURN_SPEED, 0.15),
}


def read_key():
    """One key press from the terminal, without waiting for Enter."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def ask_room():
    while True:
        name = clean_room_name(input("Room name (e.g. kitchen, bedroom): "))
        if name:
            return name


def main():
    camera = Picamera2()
    camera.configure(camera.create_still_configuration(
        main={"size": (640, 480)}, transform=Transform(hflip=1, vflip=1)))  # camera is mounted upside down
    camera.start()
    time.sleep(1)
    room = ask_room()
    print(__doc__.split("\n\n")[2])
    try:
        while True:
            key = read_key().lower()
            if key == "q":
                break
            elif key in MOVES:
                name, speed, seconds = MOVES[key]
                guard = picibot.obstacle_ahead if name == "forward" else None
                if getattr(motors, name)(speed=speed, duration=seconds, guard=guard) is False:
                    print("⚠️  Obstacle ahead")
            elif key == "n":
                room = ask_room()
            elif key == "p":
                print("📸", save_photo(picibot.ROOMS_DIR, room, camera.capture_array()))
            elif key == "o":
                n = search.scan_steps(picibot.CAMERA_HFOV_DEG)
                for i in range(n):
                    if i:
                        search.turn_by(motors, 360 / n)
                        time.sleep(search.SETTLE_S)
                    print("📸", save_photo(picibot.ROOMS_DIR, room, camera.capture_array()))
            elif key == "t":
                motors.turn_right(speed=search.TURN_SPEED, duration=360 / search.TURN_DEG_PER_S)
                print(f"Turned for {360 / search.TURN_DEG_PER_S:.2f}s at "
                      f"TURN_DEG_PER_S = {search.TURN_DEG_PER_S:.0f}")
    except KeyboardInterrupt:
        pass
    finally:
        motors.stop()
        camera.stop()


if __name__ == "__main__":
    main()
