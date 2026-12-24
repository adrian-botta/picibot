# PiciBot v2 Architecture — Layered Control

The current design (frame → LLM → action) works but has a fundamental problem: the LLM response takes 1–3 s, during which the robot has moved. The v2 architecture fixes this by stacking layers that run at different speeds, each with a narrow job and a clear handoff to the layer below.

**The most important rule: the LLM never touches steering.** Each layer hands the one below it a target; the faster layer is responsible for reaching it.

---

## The layer stack

```
┌──────────────────────────────────────────────────────────┐
│  Layer 1 — LLM Planner         ~0.5–2 Hz                │
│  Sees the scene, names a target, sets a speed mode       │
│  Output: JSON plan (target name, bearing, speed_mode)    │
├──────────────────────────────────────────────────────────┤
│  Layer 2 — Local Perception     10–20 Hz                 │
│  Re-finds the target every frame via OpenCV / YOLO       │
│  Output: current target bearing (degrees)                │
├──────────────────────────────────────────────────────────┤
│  Layer 3 — Local Planner        10–20 Hz                 │
│  Generates steering arcs, scores vs obstacle sectors     │
│  Output: target_heading, target_speed                    │
├──────────────────────────────────────────────────────────┤
│  Layer 4 — PID / Motor Control  100 Hz                   │
│  IMU-based heading hold, wheel-encoder speed control     │
│  Runs on microcontroller (ESP32 / Pico)                  │
└──────────────────────────────────────────────────────────┘
```

---

## Layer 1 — LLM Planner

Ask the model for a **plan**, not a motor command. Structured output only — no prose.

```json
{
  "target": "orange cone",
  "target_bearing_deg": -12,
  "approx_distance": "medium",
  "speed_mode": "cautious",
  "avoid": ["chair legs right"],
  "done": false
}
```

`target` matters most — it names something local perception can find again independently.
`target_bearing_deg` is relative to the robot's current heading at frame capture time.
`speed_mode` maps to a velocity setpoint (`cautious` ≈ 0.3 m/s, `normal` ≈ 0.6 m/s, `flee` ≈ 1.0 m/s).

Run the LLM call on a background thread so it never blocks the lower layers.

---

## Layer 2 — Local Perception

By the time the LLM response arrives, the robot has moved. Re-find the target every frame.

**Option A — OpenCV tracker (lowest overhead):**  
Seed a CSRT or KCF tracker with the bounding box the LLM gives you.  
Re-locate every frame. Falls back to a class-name search if tracking is lost.

**Option B — On-device detector (more robust):**  
Run a YOLO-nano-class model (e.g., YOLOv8n) on the Pi 5 at ~10–15 fps.  
Match the LLM's `target` string to a COCO class name.

**Bearing from pixel to angle:**  
Calibrate the fisheye lens once with `cv2.fisheye.calibrate` (checkerboard, ~20 poses).  
Undistort the frame first, then:
```python
bearing_deg = math.degrees(math.atan2(u - cx, fx))
```
where `cx` and `fx` come from the camera intrinsics.

**Timestamp correction:**  
Tag every frame with a timestamp. When the LLM's plan arrives, use IMU-integrated yaw to rotate the bearing for how much the robot turned since that frame was taken. This keeps the target heading current even with 1–2 s API latency.

**Rough distance — ground plane method:**  
With a known camera height and downward tilt, the image row where an object touches the floor gives its distance. A cheap ToF or ultrasonic sensor backs this up.

---

## Layer 3 — Local Planner

Don't steer straight at the target. Generate candidate arcs, discard blocked ones, score the rest.

```
1. Generate 5–9 candidate steering arcs (spread across ±45° from current heading).
2. For each arc, check if it enters any occupied obstacle sector (from HC-SR04 or depth map).
3. Score the remaining arcs by |arc_heading - target_heading|.
4. Pick the lowest-scoring arc.
5. Output: (target_heading, target_speed)
```

This gives obstacle avoidance for free. Speed scheduling: reduce `target_speed` as steering angle increases, and as the nearest obstacle gets closer.

---

## Layer 4 — PID / Motor Control (microcontroller)

Runs at 100 Hz on an ESP32, Pico, or Arduino. Receives `(target_heading, target_speed)` over serial from the Pi.

**Steering — PD on heading error:**
```
error = target_heading - imu_yaw
steering_output = Kp * error + Kd * d(error)/dt
```
Keep I small or zero — integral on steering causes oscillation.  
For Ackermann (servo) steering, consider **pure pursuit** instead: converts a look-ahead point directly to a steering angle, often smoother than PD on bearing.

**Speed — PI + feedforward on wheel encoder velocity:**
```
speed_output = Kp_v * (target_speed - measured_speed)
             + Ki_v * integral_error
             + Kff * target_speed
```

**Standard hygiene:**
- Anti-windup on both loops
- Output clamps (motor PWM limits)
- Rate limit on setpoint changes
- Derivative on the measurement, not the error (avoids setpoint-change spikes)

**Safety features (microcontroller enforces these without Pi involvement):**
- **Watchdog:** if no setpoint arrives within ~300 ms, stop.
- **Hard distance stop:** brake immediately if the front sensor reads < threshold, regardless of what the Pi says.

---

## Hardware split

```
┌─────────────── Raspberry Pi 5 ─────────────────┐
│  Picamera2 capture loop (10–20 Hz)             │
│  OpenCV tracker / YOLO-nano inference          │
│  Local planner (arc scoring)                   │
│  LLM planner (async thread, ~0.5–2 Hz)         │
│  Serial TX: (target_heading, target_speed)     │
└────────────────────────┬───────────────────────┘
                         │ UART / USB serial
┌────────────── ESP32 / Pico / Arduino ──────────┐
│  IMU (MPU-6050 or ICM-42688) @ 100 Hz          │
│  Wheel encoders                                │
│  Heading PD loop                               │
│  Speed PI + feedforward loop                   │
│  HC-SR04 hard stop                             │
│  Watchdog timer                                │
└────────────────────────────────────────────────┘
```

---

## Build order (bottom-up)

Debugging layered systems with the LLM in the loop is painful. Build up:

1. **PID firmware** — flash the microcontroller, type in `(heading, speed)` by hand over serial, verify it holds heading and speed. No Pi, no camera.
2. **Perception only** — on the Pi, run the OpenCV tracker or YOLO against a live feed and verify it can follow a colored object with a correct bearing readout. No LLM.
3. **Local planner** — feed the tracker's bearing into the arc scorer and verify it picks sane arcs around obstacles.
4. **LLM on top** — add the async planner thread last. The lower layers are already smooth; the LLM just updates the target.

If the robot is jerky, it's almost always layers 3 or 4 — fix those first.

---

## Current state (as of chassis arrival)

The v1 code (`picibot.py`) implements only a flat LLM → motor pipeline. It's a valid starting point for integration testing once the chassis is wired, but the motion will be choppy (3-second decision cycle, blocking calls, no heading hold).

The v2 architecture above is the target. Start with Layer 4 (PID firmware), then Layer 2 (tracker), then Layer 3 (arc planner), then drop the LLM into Layer 1.

## Progress

- **Privacy-preserving perception (added to v1):** the Pi makes a Depth Anything V2 depth map and runs a YOLOX-Nano cat detector; only the depth image and a line of text about the cat go to the LLM (`depth.py`, `cat_detector.py`). The depth map is relative, not metric, so it isn't used for stopping.
- **Layer 2 (partial):** `cat_detector.py` finds the cat and turns its pixel column into a bearing with a pinhole approximation (`bearing_deg`). Still to do: fisheye calibration, per-frame tracking, IMU timestamp correction.
- **Layer 1 (wired in):** the model returns a plan of up to 3 legs (toward the cat, away, open floor, a heading picked from the depth map, or a trick) instead of one motor command. It's asked on a background thread at most every `DECISION_INTERVAL` (1 s) while the robot drives (`autopilot.py`).
- **Layer 3 (wired in):** `local_planner.py` scores candidate arcs against blocked sectors from each depth frame (`autopilot.blocked_sectors`, thresholds still to tune on real frames) and schedules speed by turn angle and front distance. `autopilot.py` turns the chosen arc into left and right wheel powers.
- **Layer 4:** no microcontroller yet. Until there is one, `autopilot.Steering` stands in on the Pi: a 20 Hz thread that holds the wheel powers between frames, stops forward motion for the front sensor, has a 1 s watchdog, and estimates yaw from the wheel powers (no IMU or encoders, so heading legs drift; cat and open-floor legs are re-found every frame). An IMU would make heading legs and sharp turns accurate.
- **v1 safety:** forward and zigzag moves are now cut short within 50 ms by the front sensor, a failed sensor reading counts as an obstacle, and unknown or failed LLM answers pause instead of moving.
