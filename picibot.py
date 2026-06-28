import base64
import json
import time
import cv2
from picamera2 import Picamera2
from openai import OpenAI
from motors import forward, backward, turn_left, turn_right, spin, zigzag, stop
from sensor import is_obstacle_close

# ── Config ──────────────────────────────────────────────
MODEL = "gpt-4.1-mini"
DECISION_INTERVAL = 3       # seconds between AI decisions
OBSTACLE_THRESHOLD_CM = 15  # emergency stop distance

SYSTEM_PROMPT = """You are the brain of a small wheeled robot cat toy on the floor.
You see what the robot's front-facing wide-angle camera sees.

Your ONLY job: keep the cat entertained by moving unpredictably.

Rules:
- If you see a cat CLOSE (filling much of the frame): FLEE erratically — zigzag or spin then dart away.
- If you see a cat at MEDIUM distance: do something enticing — pause briefly, wiggle, then bolt.
- If you see a cat FAR away: move toward it slowly to get its attention.
- If you see NO cat: wander randomly to attract attention.
- Vary your behavior! Don't repeat the same move twice in a row.
- Be unpredictable — cats lose interest in predictable movement.

Respond with ONLY a JSON object, no other text:
{
  "action": "forward" | "backward" | "turn_left" | "turn_right" | "spin" | "zigzag" | "pause",
  "speed": "slow" | "fast",
  "duration": 0.5 to 3.0,
  "reasoning": "brief 5-word max explanation"
}"""

# ── Camera setup ────────────────────────────────────────
camera = Picamera2()
config = camera.create_still_configuration(main={"size": (640, 480)})
camera.configure(config)
camera.start()
time.sleep(1)  # let camera warm up

client = OpenAI()

# ── Action dispatcher ───────────────────────────────────
ACTIONS = {
    "forward": forward,
    "backward": backward,
    "turn_left": turn_left,
    "turn_right": turn_right,
    "spin": spin,
    "zigzag": zigzag,
}


def capture_frame_b64():
    """Capture a camera frame and return as base64 JPEG"""
    frame = camera.capture_array()
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, jpeg = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return base64.b64encode(jpeg).decode('utf-8')


def ask_ai(image_b64):
    """Send frame to vision API, return parsed action dict"""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What should I do next?"},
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
        return {"action": "spin", "speed": "slow", "duration": 1.0, "reasoning": "API error fallback"}


def execute_action(action_dict):
    """Execute a movement action from the AI's response"""
    action_name = action_dict.get("action", "pause")
    speed = 1.0 if action_dict.get("speed") == "fast" else 0.5
    duration = min(max(float(action_dict.get("duration", 1.0)), 0.3), 3.0)

    if action_name == "pause":
        print(f"  ⏸  Pausing for {duration:.1f}s")
        stop()
        time.sleep(duration)
        return

    action_fn = ACTIONS.get(action_name, forward)
    print(f"  🚗 {action_name} (speed={speed}, duration={duration:.1f}s)")
    action_fn(speed=speed, duration=duration)


# ── Main loop ───────────────────────────────────────────
def main():
    print("╔══════════════════════════════════╗")
    print("║   PiciBot starting — Ctrl+C to  ║")
    print("║   stop at any time               ║")
    print("╚══════════════════════════════════╝")
    print()

    try:
        while True:
            # Safety check: stop if obstacle is too close
            if is_obstacle_close(OBSTACLE_THRESHOLD_CM):
                print("⚠️  Obstacle detected! Backing up...")
                backward(speed=0.5, duration=0.5)
                turn_left(speed=0.8, duration=0.5)
                continue

            # Capture and think
            print("📷 Capturing frame...")
            image_b64 = capture_frame_b64()

            print("🧠 Asking AI...")
            action = ask_ai(image_b64)
            print(f"  💬 {action.get('reasoning', '?')}")

            # Execute the action (this blocks for the duration)
            execute_action(action)

            # Small pause before next decision
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n🛑 Stopping PiciBot...")
        stop()
        camera.stop()


if __name__ == "__main__":
    main()
