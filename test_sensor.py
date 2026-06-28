from sensor import get_distance_cm
import time

for i in range(20):
    d = get_distance_cm()
    print(f"Distance: {d:.1f} cm")
    time.sleep(0.5)
