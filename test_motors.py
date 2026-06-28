from motors import forward, backward, turn_left, turn_right, spin, stop
import time

print("Testing forward...")
forward(speed=0.5, duration=1)
time.sleep(0.5)

print("Testing backward...")
backward(speed=0.5, duration=1)
time.sleep(0.5)

print("Testing turn left...")
turn_left(speed=0.5, duration=1)
time.sleep(0.5)

print("Testing turn right...")
turn_right(speed=0.5, duration=1)
time.sleep(0.5)

print("Testing spin...")
spin(speed=0.8, duration=1)

print("Done!")
stop()
