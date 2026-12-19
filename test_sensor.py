from sensor import get_distance_cm
import time

for i in range(20):
    d = get_distance_cm()
    print("Distance: sensor error" if d is None else f"Distance: {d:.1f} cm")
    time.sleep(0.5)
