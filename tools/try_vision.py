"""Try the on-robot perception on one frame and see what the vision model makes of it.

    python tools/try_vision.py                   # camera frame -> depth + cat detector -> OpenAI
    python tools/try_vision.py --image cat.jpg   # use a saved photo instead of the camera
    python tools/try_vision.py --no-ai           # local timings only, nothing sent anywhere
    python tools/try_vision.py --also-photo      # ALSO send the real photo, to compare answers

Saves what was sent as depth.jpg (and the cat line is printed) so you can see it.
--also-photo sends the camera photo to OpenAI; leave it off to keep the photo on the Pi.
"""
import argparse
import base64
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import picibot  # noqa: E402  (importing is safe: hardware starts in setup())
from depth import DepthEstimator  # noqa: E402
from cat_detector import CatDetector  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--image")
parser.add_argument("--no-ai", action="store_true")
parser.add_argument("--also-photo", action="store_true")
parser.add_argument("--runs", type=int, default=5, help="repeat local steps to average timings")
args = parser.parse_args()

if args.image:
    frame = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (640, 480))
else:
    from libcamera import Transform
    from picamera2 import Picamera2
    camera = Picamera2()
    camera.configure(camera.create_still_configuration(
        main={"size": (640, 480)}, transform=Transform(hflip=1, vflip=1)))  # camera is mounted upside down
    camera.start()
    time.sleep(1)
    frame = camera.capture_array()
    camera.stop()

t = time.monotonic()
picibot.depth_estimator = DepthEstimator(picibot.DEPTH_BACKEND, picibot.DEPTH_MODEL,
                                         input_width=picibot.DEPTH_INPUT_WIDTH)
picibot.cat_detector = CatDetector(picibot.CAT_DETECTOR_MODEL,
                                   score_threshold=picibot.CAT_SCORE_THRESHOLD)
print(f"Models loaded in {time.monotonic() - t:.1f}s")

picibot.VISION_INPUT = "depth"
for _ in range(args.runs):
    prompt, image_b64, text = picibot.perceive(frame)
with open("depth.jpg", "wb") as f:
    f.write(base64.b64decode(image_b64))
print("Saved depth.jpg")

if not args.no_ai:
    from openai import OpenAI
    picibot.client = OpenAI()
    t = time.monotonic()
    print("Depth answer:", picibot.ask_ai(prompt, image_b64, text), f"({time.monotonic() - t:.1f}s)")
    if args.also_photo:
        t = time.monotonic()
        answer = picibot.ask_ai(picibot.PHOTO_PROMPT, picibot.photo_to_b64(frame), "What should I do next?")
        print("Photo answer:", answer, f"({time.monotonic() - t:.1f}s)")
