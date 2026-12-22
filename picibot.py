import base64
import json
import os
import time
import cv2
from libcamera import Transform
from picamera2 import Picamera2
from openai import OpenAI
import motors
from motors import forward, backward, turn_left, turn_right, spin, zigzag, stop
from sensor import is_obstacle_close

# ── Config ──────────────────────────────────────────────
MODEL = "gpt-4.1-mini"
DECISION_INTERVAL = 3       # minimum seconds between AI decisions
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

Rules:
- If the cat is CLOSE: FLEE erratically — zigzag or spin then dart away.
- If the cat is at MEDIUM distance: do something enticing — pause briefly, wiggle, then bolt.
- If the cat is FAR away: move toward it slowly to get its attention.
- If there is NO cat: wander randomly to attract attention.
- Vary your behavior! Don't repeat the same move twice in a row.
- Be unpredictable — cats lose interest in predictable movement.

Respond with ONLY a JSON object, no other text:
{
  "action": "forward" | "backward" | "turn_left" | "turn_right" | "spin" | "zigzag" | "pause",
  "speed": "slow" | "fast",
  "duration": 0.5 to 3.0,
  "reasoning": "brief 5-word max explanation"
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

ACTIONS = {
    "forward": forward,
    "backward": backward,
    "turn_left": turn_left,
    "turn_right": turn_right,
    "spin": spin,
    "zigzag": zigzag,
}

# Moves that drive toward what's in front, so the front distance sensor can cut them short
GUARDED_ACTIONS = {"forward", "zigzag"}

PAUSE = {"action": "pause", "speed": "slow", "duration": 1.0}

camera = None
client = None
depth_estimator = None
cat_detector = None
searcher = None


def setup():
    global camera, client, depth_estimator, cat_detector, searcher
    camera = Picamera2()
    config = camera.create_still_configuration(
        main={"size": (640, 480)}, transform=Transform(hflip=1, vflip=1))  # camera is mounted upside down
    camera.configure(config)
    camera.start()
    time.sleep(1)  # let camera warm up

    client = OpenAI()

    if VISION_INPUT == "depth" or SEARCH:
        from depth import DepthEstimator
        from cat_detector import CatDetector
        print("Loading depth model and cat detector...")
        depth_estimator = DepthEstimator(DEPTH_BACKEND, DEPTH_MODEL, input_width=DEPTH_INPUT_WIDTH)
        cat_detector = CatDetector(CAT_DETECTOR_MODEL, score_threshold=CAT_SCORE_THRESHOLD)

    if SEARCH:
        from search import Searcher
        from rooms import RoomModel, Habits
        rooms = RoomModel.load(ROOMS_DIR)
        habits = None
        if rooms is not None:
            print(f"Rooms taught: {', '.join(rooms.names)}")
            habits = Habits(rooms.names, os.path.join(ROOMS_DIR, "sightings.csv"))
        searcher = Searcher(capture_rgb, cat_detector.detect, depth01, obstacle_ahead, motors,
                            CAMERA_HFOV_DEG, rooms, habits)


def obstacle_ahead():
    return is_obstacle_close(OBSTACLE_THRESHOLD_CM)


def capture_rgb():
    """Capture a camera frame as an RGB array"""
    return camera.capture_array()


def depth01(frame):
    """Normalised depth map of a frame, 1 = nearest (for the search)"""
    from depth import normalize
    return normalize(depth_estimator.predict(frame))


def photo_to_b64(frame):
    """Encode a camera frame as base64 JPEG"""
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return base64.b64encode(jpeg).decode('utf-8')


def perceive(frame, cats=None):
    """Turn a camera frame into what the vision model sees: (prompt, image_b64, text).

    In depth mode the photo itself is dropped here; only the depth image and a
    line of text about the cat go on. Pass `cats` if the cat detector already ran on this frame.
    """
    if VISION_INPUT == "photo":
        return PHOTO_PROMPT, photo_to_b64(frame), "What should I do next?"

    from depth import normalize, depth_to_jpeg_b64
    from cat_detector import describe_cat

    t0 = time.monotonic()
    depth = depth_estimator.predict(frame)
    t1 = time.monotonic()
    timings = f"  ⏱  depth {t1 - t0:.2f}s"
    if cats is None:
        cats = cat_detector.detect(frame)
        timings += f", cat detector {time.monotonic() - t1:.2f}s"
    h, w = frame.shape[:2]
    cat_text = describe_cat(cats, w, h, CAMERA_HFOV_DEG, depth01=normalize(depth))
    print(timings)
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
            max_tokens=100,
            temperature=1.0  # high temperature = more unpredictable behavior
        )

        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            raw = raw.rsplit("```", 1)[0]

        return json.loads(raw)

    except Exception as e:
        print(f"AI error: {e}")
        return dict(PAUSE, reasoning="API error fallback")


def execute_action(action_dict):
    """Execute a movement action from the AI's response.

    Anything we don't understand becomes a pause, never a move.
    """
    action_name = action_dict.get("action", "pause")
    speed = 1.0 if action_dict.get("speed") == "fast" else 0.5
    try:
        duration = min(max(float(action_dict.get("duration", 1.0)), 0.3), 3.0)
    except (TypeError, ValueError):
        duration = 1.0

    action_fn = ACTIONS.get(action_name)
    if action_fn is None:
        if action_name != "pause":
            print(f"  ❓ Unknown action {action_name!r}, pausing instead")
        print(f"  ⏸  Pausing for {duration:.1f}s")
        stop()
        time.sleep(duration)
        return

    guard = obstacle_ahead if action_name in GUARDED_ACTIONS else None
    print(f"  🚗 {action_name} (speed={speed}, duration={duration:.1f}s)")
    completed = action_fn(speed=speed, duration=duration, guard=guard)
    if completed is False:
        print("  ⚠️  Obstacle ahead, move cut short")


def next_mode(mode, cat_seen, last_cat, now):
    """Play while the cat is around; back to searching once she's been gone LOST_AFTER_S.
    Returns (mode, last time the cat was seen)."""
    if cat_seen:
        return "play", now
    if SEARCH and mode == "play" and now - last_cat > LOST_AFTER_S:
        return "search", last_cat
    return mode, last_cat


# ── Main loop ───────────────────────────────────────────
def main():
    print("╔══════════════════════════════════╗")
    print("║   PiciBot starting — Ctrl+C to  ║")
    print("║   stop at any time               ║")
    print("╚══════════════════════════════════╝")
    print()

    setup()
    last_decision = 0.0
    mode = "search" if SEARCH else "play"
    last_cat = time.monotonic()

    try:
        while True:
            # Safety check: back away if an obstacle is too close (or the sensor failed)
            if obstacle_ahead():
                print("⚠️  Obstacle detected! Backing up...")
                backward(speed=0.5, duration=0.5)
                turn_left(speed=0.8, duration=0.5)
                continue

            if mode == "search":
                print("🔎 Looking for the cat (on the Pi, no AI)...")
                searcher.search()
                mode, last_cat = "play", time.monotonic()
                print("🎉 Found her, playing!")
                continue

            # Don't decide more often than DECISION_INTERVAL
            wait = DECISION_INTERVAL - (time.monotonic() - last_decision)
            if wait > 0:
                time.sleep(wait)
            last_decision = time.monotonic()

            # Capture and think
            print("📷 Capturing frame...")
            frame = capture_rgb()
            cats = cat_detector.detect(frame) if cat_detector is not None else None
            mode, last_cat = next_mode(mode, bool(cats), last_cat, time.monotonic())
            if mode == "search":
                print("😿 Lost her, searching again")
                continue
            prompt, image_b64, text = perceive(frame, cats)

            print("🧠 Asking AI...")
            t = time.monotonic()
            action = ask_ai(prompt, image_b64, text)
            print(f"  💬 {action.get('reasoning', '?')} ({time.monotonic() - t:.1f}s)")

            # Execute the action (blocks for the duration, or until an obstacle cuts it short)
            execute_action(action)

    except KeyboardInterrupt:
        print("\n🛑 Stopping PiciBot...")
        stop()
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()
