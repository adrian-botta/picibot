import base64
import json
import os
import time
import cv2
from libcamera import Transform
from picamera2 import Picamera2
from openai import OpenAI
import motors
from motors import stop
from sensor import get_distance_cm, is_obstacle_close

# ── Config ──────────────────────────────────────────────
MODEL = "gpt-4.1-mini"
AI_TIMEOUT_S = 10           # give up on a vision model answer after this long (then pause)
DECISION_INTERVAL = 1       # minimum seconds between asking the AI for a new plan. It's asked
                            # in the background while the robot drives (autopilot.py)
OBSTACLE_THRESHOLD_CM = 15  # emergency stop distance

# What the vision model gets to see:
#   "depth" — a depth map made on the Pi, plus the local cat detector's findings as text.
#             The camera photo never leaves the robot.
#   "photo" — the camera photo itself (the original behaviour).
VISION_INPUT = "depth"

DEPTH_BACKEND = "onnx"                                # "onnx" or "torch"
DEPTH_MODEL = "models/depth_anything_v2_small.onnx"   # torch: a Hugging Face id, e.g.
                                                      # "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_INPUT_WIDTH = 308     # model input width in px (multiple of 14). 518 = full quality, slower
DEPTH_IMAGE_WIDTH = 320     # width of the depth image sent to the vision model
DEPTH_GAMMA = 0.5           # <1 shows more detail far away in that image; 1 = linear

CAT_DETECTOR_MODEL = "models/yolox_nano.onnx"
CAT_SCORE_THRESHOLD = 0.35  # raise if it sees cats that aren't there, lower if it misses them
CAMERA_HFOV_DEG = 66        # Camera Module 3 (standard lens), horizontal. Wide would be 102

# When no cat is in view, look for her on the Pi (search.py) instead of asking the AI.
# False = the old behaviour: the AI is told to wander randomly.
SEARCH = True
LOST_AFTER_S = 20           # no cat seen for this long while playing -> back to searching
ROOMS_DIR = "rooms"         # taught rooms and the sightings log (tools/teach_rooms.py). Optional

ACTION_RULES = """Your ONLY job: keep the cat entertained by moving unpredictably.

You choose WHERE to go, not how to steer. The robot steers there itself, in smooth curves,
looking again many times a second and swerving around obstacles it sees. Plan a few seconds
ahead as up to 3 legs, done one after another. You'll be asked again about once a second while
it drives: a new answer replaces the old plan, so if your plan is still good, send it again.

Each leg's "go" is one of:
- "cat": curve toward the cat (the robot keeps finding her itself as it goes)
- "away": turn away from the cat and dart off
- "open": head for the most open floor
- "heading": go in a direction you pick from the image, "heading_deg" degrees right (+) or
  left (-) of straight ahead: for the first leg, straight ahead in this image; for later legs,
  where the robot points when that leg starts. Use it for a gap between obstacles, or to turn
  a corner. -180 to 180; beyond about 40 it turns in place first
- "zigzag": a quick erratic wiggle forward; "spin": spin in place; "pause": stand still

Rules:
- If the cat is CLOSE: FLEE erratically — zigzag or spin then dart away.
- If the cat is at MEDIUM distance: do something enticing — pause briefly, wiggle, then bolt.
- If the cat is FAR away: move toward it slowly to get its attention.
- If there is NO cat: wander to attract attention.
- Vary your behavior over time, and be unpredictable — cats lose interest in predictable
  movement.

Respond with ONLY a JSON object, no other text:
{
  "legs": [
    {"go": "cat" | "away" | "open" | "heading" | "zigzag" | "spin" | "pause",
     "heading_deg": -180 to 180 (only for "heading"),
     "speed": "slow" | "fast",
     "seconds": 0.5 to 3.0}
  ],
  "reasoning": "what you see and why this plan, one short sentence",
  "plan": "what you'll try after these legs, one short sentence"
}"""

PHOTO_PROMPT = """You are the brain of a small wheeled robot cat toy on the floor.
You see what the robot's front-facing wide-angle camera sees.
A cat filling much of the frame is CLOSE; clearly visible but smaller is MEDIUM; small in the distance is FAR.

""" + ACTION_RULES

DEPTH_PROMPT = """You are the brain of a small wheeled robot cat toy on the floor.
You get a DEPTH MAP from the robot's front-facing wide-angle camera, not a photo:
brighter = closer, darker = farther away. It shows shapes and distances only, no colours or
textures, and the brightness scale is relative to each image.
Use it to see open floor (where you can drive) and walls, furniture and other obstacles.

An on-board cat detector looked at the real camera image and tells you, as text, whether it saw
a cat, its direction (degrees left or right of straight ahead), how much of the view it fills and
how near it is (nearness: 1 = nearest thing in view, 0 = farthest). Trust the detector about the
cat rather than guessing from shapes in the depth map. It can miss a cat that is partly hidden.
Roughly: fills over 25% of the view = CLOSE, 5–25% = MEDIUM, under 5% = FAR.
Prefer turning toward open floor over driving at nearby obstacles.

""" + ACTION_RULES

PAUSE = {"legs": [{"go": "pause", "seconds": 1.0}]}

camera = None
client = None
depth_estimator = None
cat_detector = None
rooms = None
habits = None


def open_camera():
    cam = Picamera2()
    config = cam.create_still_configuration(
        main={"size": (640, 480)}, transform=Transform(hflip=1, vflip=1))  # camera is mounted upside down
    cam.configure(config)
    cam.start()
    time.sleep(1)  # let camera warm up
    return cam


def load_depth():
    global depth_estimator
    from depth import DepthEstimator
    print("Loading depth model...")
    depth_estimator = DepthEstimator(DEPTH_BACKEND, DEPTH_MODEL, input_width=DEPTH_INPUT_WIDTH)


def load_brain(ai_required=True):
    """The cat detector, taught rooms and the vision model client. With ai_required=False (the
    phone remote) a missing OpenAI key leaves `client` as None instead of stopping: the robot
    can still search, and pauses when it would have asked the model."""
    global client, cat_detector, rooms, habits
    if VISION_INPUT == "depth" or SEARCH:
        from cat_detector import CatDetector
        print("Loading cat detector...")
        cat_detector = CatDetector(CAT_DETECTOR_MODEL, score_threshold=CAT_SCORE_THRESHOLD)
    if SEARCH:
        from rooms import RoomModel, Habits
        rooms = RoomModel.load(ROOMS_DIR)
        if rooms is not None:
            print(f"Rooms taught: {', '.join(rooms.names)}")
            habits = Habits(rooms.names, os.path.join(ROOMS_DIR, "sightings.csv"))
    try:
        client = OpenAI()
    except Exception as e:
        if ai_required:
            raise
        print(f"⚠️  No vision model ({e}). It can search, but will only pause once it finds her.")
        client = None


def setup():
    global camera
    camera = open_camera()
    if VISION_INPUT == "depth" or SEARCH:
        load_depth()
    load_brain()


def make_autopilot(gate, report=None, capture=None, depth=None):
    """Automatic mode (autopilot.py) built from this file's settings, camera and models.
    The phone remote passes its own `capture` and `depth`, shared with its depth view."""
    from autopilot import Autopilot
    from depth import normalize
    if depth is None and depth_estimator is not None:
        depth = depth_estimator.predict
    return Autopilot(capture or capture_rgb, cat_detector.detect if cat_detector else None,
                     depth, normalize, think, motors, obstacle_ahead, CAMERA_HFOV_DEG, gate,
                     report=report, search=SEARCH, rooms=rooms, habits=habits,
                     decision_interval=DECISION_INTERVAL, lost_after_s=LOST_AFTER_S,
                     play_depth=VISION_INPUT == "depth", distance_cm=get_distance_cm)


def obstacle_ahead():
    return is_obstacle_close(OBSTACLE_THRESHOLD_CM)


def capture_rgb():
    """Capture a camera frame as an RGB array"""
    return camera.capture_array()


def photo_to_b64(frame):
    """Encode a camera frame as base64 JPEG"""
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return base64.b64encode(jpeg).decode('utf-8')


def perceive(frame, cats=None, depth=None):
    """Turn a camera frame into what the vision model sees: (prompt, image_b64, text).

    In depth mode the photo itself is dropped here; only the depth image and a
    line of text about the cat go on. Pass `cats` and `depth` if they were already made
    from this frame.
    """
    if VISION_INPUT == "photo":
        return PHOTO_PROMPT, photo_to_b64(frame), "What should I do next?"

    from depth import normalize, depth_to_jpeg_b64
    from cat_detector import describe_cat

    timings = []
    t0 = time.monotonic()
    if depth is None:
        depth = depth_estimator.predict(frame)
        timings.append(f"depth {time.monotonic() - t0:.2f}s")
    t1 = time.monotonic()
    if cats is None:
        cats = cat_detector.detect(frame)
        timings.append(f"cat detector {time.monotonic() - t1:.2f}s")
    h, w = frame.shape[:2]
    cat_text = describe_cat(cats, w, h, CAMERA_HFOV_DEG, depth01=normalize(depth))
    if timings:
        print("  ⏱  " + ", ".join(timings))
    print(f"  🐈 {cat_text}")
    image = depth_to_jpeg_b64(depth, width=DEPTH_IMAGE_WIDTH, gamma=DEPTH_GAMMA)
    return DEPTH_PROMPT, image, f"{cat_text}\nWhat should I do next?"


def ask_ai(prompt, image_b64, text):
    """Send an image to the vision API, return parsed action dict"""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=300,
            temperature=1.0,  # high temperature = more unpredictable behavior
            timeout=AI_TIMEOUT_S,
        )

        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            raw = raw.rsplit("```", 1)[0]

        return json.loads(raw)

    except Exception as e:
        print(f"AI error: {e}")
        return dict(PAUSE, reasoning=f"API error fallback ({type(e).__name__})")


def last_move_text(last):
    """Remind the model of its current plan and how far along it is: each question is asked
    fresh, so without this it can't keep to its own plan or avoid repeating itself."""
    if not last:
        return ""
    from autopilot import describe_plan
    doing = f" Doing now: {str(last['doing'])[:200]}." if last.get("doing") else ""
    plan = f" Your plan after that: {str(last['plan'])[:200]}" if last.get("plan") else ""
    return f"Your current plan: {describe_plan(last)}.{doing}{plan}\n"


def think(frame, cats, depth, last=None):
    """Ask the vision model what to do. Returns (answer dict, the text it was told)."""
    prompt, image_b64, text = perceive(frame, cats, depth)
    text = last_move_text(last) + text
    if client is None:
        return dict(PAUSE, reasoning="No vision model on the Pi (no OpenAI key), so pausing"), text
    print("🧠 Asking AI...")
    return ask_ai(prompt, image_b64, text), text


# ── Main loop ───────────────────────────────────────────
def main():
    print("╔══════════════════════════════════╗")
    print("║   PiciBot starting — Ctrl+C to  ║")
    print("║   stop at any time               ║")
    print("╚══════════════════════════════════╝")
    print()

    from autopilot import Gate
    setup()
    try:
        make_autopilot(Gate(stop)).run()  # the loop itself is in autopilot.py
    except KeyboardInterrupt:
        print("\n🛑 Stopping PiciBot...")
    finally:
        stop()
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()
