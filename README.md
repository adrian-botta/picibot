# PiciBot 🐱🤖

An AI-powered cat toy: a small wheeled robot that watches the world through a camera,
asks a vision model what to do, and drives around unpredictably to keep a cat entertained.

It runs on a Raspberry Pi 5. A few times a second it captures a frame, turns it into a depth map
and looks for the cat on the Pi itself. About once a second it sends only the depth map and the
cat's position to a vision model, which plans where to go next (dart away, curve toward her,
take the gap between two chairs, spin…) based on whether there's a cat — and how close. The Pi
steers there itself in smooth curves, from every depth frame, without stopping to wait for the
model. An ultrasonic sensor stops it from driving into walls.
The camera photo never leaves the robot (unless you set `VISION_INPUT = "photo"`).

When the cat isn't around, it goes looking for her on the Pi alone, with no cloud call: it
drives toward open space, and every 20 to 30 seconds it stops, turns a full circle looking for
her, jiggles to make noise, and waits for her to come over. Once it sees her, the play rules
above take over; if she's gone for 20 seconds, it starts searching again.

## How it works

```
                ┌─────────────────────── Raspberry Pi 5 ───────────────────────┐
   camera ─────▶│ capture frame ─┬▶ depth map (Depth Anything V2) ─┐            │
   (Arducam)    │                └▶ cat detector (YOLOX-Nano) ─────┤            │
                │      only depth image + cat text leave the Pi ◀──┘            │
                │                          │                                    │
                │          OpenAI vision (gpt-4.1-mini) ──▶ JSON plan           │
                │        ▲                                              │        │
                │        │                                              ▼        │
  HC-SR04 ─────▶│  obstacle check ──────────────────────────────▶  drive motors │
  (distance)    └───────────────────────────────────────────────────────┬───────┘
                                                                         ▼
                                                          motor driver ▶ 4WD chassis
```

1. **See** — grab a camera frame (`picamera2` + OpenCV).
2. **Look locally** — on the Pi, make a depth map (Depth Anything V2 Small) and find the cat
   (YOLOX-Nano). The cat becomes one line of text: direction, size in view, nearness.
3. **Plan** — in the background, at most every `DECISION_INTERVAL` (1 s), send the depth image
   and that line to the vision model with a prompt to behave like a skittish cat toy. It
   answers with a JSON plan of up to 3 legs, done one after another: toward Pici, away from
   her, to open floor, a direction it picked from the depth map (`heading_deg`), or a trick in
   place (`zigzag`, `spin`, `pause`), each with a speed and a time, plus a one-sentence reason.
   A newer plan replaces the old one. The next question reminds it of its plan and how far
   along it is. Anything unexpected becomes a pause.
4. **Steer** — for every depth frame, the Pi works out where the current leg's goal is now
   (it re-finds Pici each frame), picks a steering arc toward it that avoids the cluttered parts
   of the view (`local_planner.py`), and sets the left and right wheels to different powers to
   follow that curve. Goals far off to one side are turned to in place first. The wheels keep
   turning between frames, so it doesn't stop and go. See `autopilot.py`.
5. **Stay safe** — the ultrasonic sensor is checked 20 times a second while steering and stops
   any forward motion, and every 50 ms during a zigzag; between frames it triggers a
   back-up-and-turn. A failed reading counts as an obstacle, and steering stops the wheels if
   the loop stalls for a second. None of this waits on the cloud.

## Finding the cat

`search.py` runs whenever no cat is in view (`SEARCH = True` in `picibot.py`). There's no map:
the robot has no wheel encoders or gyro, so it can't keep track of where it is. Instead:

1. **Explore:** every second it looks, turns toward the most open slice of the depth map (often
   a hallway or a doorway) and drives a little. The front sensor still stops it at obstacles.
2. **Stop and scan:** after 20 to 30 seconds it turns a full circle in about 7 steps, running the
   cat detector in each direction.
3. **Jiggle and wait:** it wiggles in place for 10 seconds, then sits and watches for 20.

Turns are timed, not measured, so check `TURN_DEG_PER_S` in `search.py` on your floor (the `t`
key in `tools/teach_rooms.py`). If it's off, scans won't quite cover a full circle.

**Optional: teach it your rooms.** Run `python tools/teach_rooms.py` over SSH, name a room, drive
to a spot with `w a s d`, press `o` to take a circle of photos, and repeat for each room. The
photos stay on the Pi in `rooms/` (git-ignored). After that, each stop guesses which room it's
in from how it looks, every sighting is logged with the time and room in
`rooms/sightings.csv`, and it stays up to twice as long in rooms where Pici is usually found at
that time of day and half as long in rooms it checked in the last 15 minutes. It can't drive to
a chosen room, only spend its time better where it ends up. Delete a room's folder to forget it.

## Hardware

- Raspberry Pi 5 (8GB)
- Camera Module 3 (standard lens, 66° across; `CAMERA_HFOV_DEG` in `picibot.py`)
- OSOYOO FlexiRover 4WD chassis + motor driver (L298N-style)
- HC-SR04 ultrasonic distance sensor
- 2× 18650 batteries (motors) + USB-C power bank (Pi)

Full parts list, wiring, and GPIO pinout are in [`docs/picibot-design.md`](docs/picibot-design.md).

## Repo layout

| File | Purpose |
|------|---------|
| `picibot.py` | Settings, prompts, camera and models; runs automatic mode from the terminal |
| `autopilot.py` | Automatic mode's loop (search, then play: the model plans in the background, the Pi steers each frame), and how it stops |
| `search.py` | Search mode on the Pi: head for open space, scan, jiggle, wait |
| `rooms.py` | Room recognition from taught photos + where Pici is found when |
| `motors.py` | Motor control (forward, turn, spin, zigzag, stop) |
| `sensor.py` | HC-SR04 distance + obstacle helpers |
| `remote.py`, `web/remote.html` | Drive or watch automatic mode from your phone over Tailscale, depth view only |
| `depth.py` | Depth Anything V2 on the Pi (onnxruntime or torch) + depth image for the model |
| `cat_detector.py` | YOLOX-Nano cat detector + the text line sent to the model |
| `local_planner.py` | v2 Layer 3 arc planner (tested, not wired in until Layer 4 exists) |
| `tools/teach_rooms.py` | Drive by keyboard over SSH, take room photos, check turn timing |
| `tools/try_vision.py` | One frame through the pipeline: timings, `depth.jpg`, the model's answer |
| `tools/export_depth_onnx.py` | Export the depth model to ONNX (run once, on the Pi or a laptop) |
| `tests/` | Automated tests (no hardware needed): `pytest` |
| `test_vision.py` | Camera → vision API smoke test |
| `test_motors.py` | Drive each motor movement in turn |
| `test_sensor.py` | Print live distance readings |
| `docs/picibot-design.md` | Full step-by-step build guide |

## Setup (short version)

Runs on the Pi. See the design doc for the complete walkthrough.

```bash
cd ~/Documents/picibot
python3 -m venv --system-site-packages venv   # uses system picamera2 / gpiozero
source venv/bin/activate
pip install openai onnxruntime
export OPENAI_API_KEY="sk-..."                 # the vision model key
```

### Model files

Both go in `models/` (git-ignored).

**Cat detector** — YOLOX-Nano from the official YOLOX release (Apache-2.0, 3.6 MB):

```bash
mkdir -p models
curl -L -o models/yolox_nano.onnx \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
sha256sum models/yolox_nano.onnx   # c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d
```

**Depth model** — Depth Anything V2 Small (Apache-2.0; Base/Large are non-commercial).
Export it to ONNX once (about 100 MB). On the Pi, use a separate venv so torch stays out of the
robot's one, and the CPU-only torch build:

```bash
python3 -m venv ~/depth-export-venv
~/depth-export-venv/bin/pip install onnx transformers
~/depth-export-venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/depth-export-venv/bin/python tools/export_depth_onnx.py   # -> models/depth_anything_v2_small.onnx
```

Or export on a laptop (`pip install torch transformers onnx`, same script) and `scp` the file
into the Pi's `~/Documents/picibot/models/`.

Or skip ONNX: `pip install torch transformers` on the Pi and set `DEPTH_BACKEND = "torch"`,
`DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"` in `picibot.py`.

### Tuning (top of `picibot.py`)

| Setting | What it does |
|---------|--------------|
| `VISION_INPUT` | `"depth"` (default) or `"photo"` (old behaviour, sends the photo) |
| `DEPTH_INPUT_WIDTH` | Depth model input width. 308 default; 518 = best quality, about 4× slower |
| `DEPTH_GAMMA` | Brightness curve of the depth image. 0.5 default shows more far-away detail; 1 = linear (near things stand out more) |
| `CAT_SCORE_THRESHOLD` | Raise if it sees cats that aren't there, lower if it misses yours |
| `DECISION_INTERVAL` | Minimum seconds between asking the vision model for a new plan (it's asked in the background while driving) |
| `SEARCH` | `True` (default): look for the cat on the Pi when she's not in view. `False`: the old random wander via the AI |
| `LOST_AFTER_S` | Seconds without seeing her while playing before it searches again |

Search timings (`LEG_S`, `JIGGLE_S`, `WAIT_S`, `TURN_DEG_PER_S`, …) are at the top of `search.py`.
Steering settings (`STEER_GAIN`, `PIVOT_POWER`, `STEER_WATCHDOG_S`, and `BLOCKED_CLUTTER` for
when a slice of the depth map counts as blocked) are at the top of `autopilot.py`. Steering
also uses `TURN_DEG_PER_S` to estimate how far it has turned, so calibrate that first.

### Cooling

Fit a fan or active cooler. Without one, depth at one frame every 3 s reached 84.8°C in five
minutes. Playing now makes depth maps continuously (about 3 a second), so a cooler is a must, which is where the Pi starts slowing itself down. Check with
`vcgencmd measure_temp`; `vcgencmd get_throttled` prints `0x0` if it has never throttled since boot.

## Running

```bash
source venv/bin/activate
python test_vision.py     # confirm camera + API work
python tools/try_vision.py --no-ai   # depth + cat detector timings on the Pi, saves depth.jpg
python tools/try_vision.py --also-photo  # compare the model's answer on depth vs the photo
python test_motors.py     # confirm wiring (chassis required)
python tools/teach_rooms.py  # optional: drive around, check turns (t), teach rooms (o)
python picibot.py         # the real thing — Ctrl+C to stop
```

> **Status:** the camera→vision pipeline is tested on the Pi with photos. The depth model runs on
> the Pi 5 at about 0.33 s per frame (onnxruntime, 308 wide). The cat detector and the motor and
> sensor code are written and covered by automated tests, but haven't run on the Pi yet.
> Neither has the search mode or room recognition: their thresholds are first guesses.

## Phone remote

`remote.py` lets you drive the robot from your phone, from anywhere, with a joystick and a live
depth view. The camera photo is turned into a coloured depth map on the Pi and dropped right
there: only the depth image is sent, and nothing is saved. Expect about 2 frames a second.

It's private through [Tailscale](https://tailscale.com), a network that only your own devices
can join. Nothing on your router is opened to the internet, the server listens only on the Pi
itself, and `tailscale serve` passes it on over HTTPS to devices signed in to your Tailscale
account. A website you visit on your phone can't connect to it either (the server checks where
the connection comes from).

Safety: the wheels stop if the phone goes quiet for half a second (lost signal, page closed,
screen locked), speed is capped at `MAX_SPEED` (0.6), the 15 cm front sensor blocks forward
moves (backing up and turning still work), and only one phone can drive at a time. Settings are
at the top of `remote.py`.

### One-time setup

1. **Tailscale on the Pi.** Install it and sign in (it prints a link to open in a browser):

   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up
   ```

2. **Tailscale on your iPhone.** Install Tailscale from the App Store, sign in with the **same
   account**, and turn it on.

3. **Keep the Pi signed in.** In the [Tailscale admin console](https://login.tailscale.com/admin/machines),
   open the Pi's `…` menu and choose **Disable key expiry**. Otherwise it drops off after a few
   months and you can't reach it while you're out.

4. **Python package** (in the robot's venv):

   ```bash
   cd ~/Documents/picibot
   source venv/bin/activate
   pip install aiohttp
   ```

5. **Pass the remote on to your tailnet.** This stays on across reboots:

   ```bash
   sudo tailscale serve --bg 8080
   ```

   The first time, it may print a link to turn on HTTPS for your tailnet: open it and accept.
   It prints the address to use, like `https://picibot.tail1234.ts.net`. Use `serve`, never
   `tailscale funnel`: funnel would put the robot on the public internet.

### Driving

```bash
cd ~/Documents/picibot
source venv/bin/activate
python remote.py              # Ctrl+C to stop. Don't run picibot.py at the same time
```

On your phone, with Tailscale on, open the address from step 5 in Safari. Hold and drag the
blue knob to drive; let go or tap **Stop** to stop. "Add to Home Screen" makes it open like an
app. `python remote.py --no-camera` drives without the depth view or automatic mode (lighter
on the battery).

### Watching automatic mode

Tap **Automatic**, then **Start automatic mode**. The robot drives itself with the same loop as
`picibot.py` (search on the Pi until it sees Pici, then play: the model plans, the Pi steers),
and the page shows what it's doing as it goes:

- **Doing:** the current step and what it plans next, e.g. "Exploring: head for open floor for
  24 s, then stop, look all around, jiggle and wait".
- **Doing** while playing shows how it's steering right now, e.g. "Toward Pici: curving 12°
  right" or "Head 90° left: turning in place left".
- **Last decision:** the plan it chose, e.g. "Head 20° right, slow, 2.0 s, then spin, fast,
  1.0 s". For the vision model's plans you also get its reason ("Why") and what it means to do
  after ("Next"), and how long it took to answer (the robot keeps driving meanwhile).
- **Sees:** the cat detector's finding (direction, how much of the view, how sure) and the most
  open floor.
- On the depth view: a green box around the cat, a bar along the bottom showing how open each
  direction looks (green open, red cluttered), a white line to the most open way, and a blue
  curve for the way it's steering.
- **Log:** the last 40 steps, decisions and safety stops, newest first.

The depth view shows the depth maps the robot is deciding from. While it scans and waits it
only runs the cat detector, so the view then refreshes about every 2 seconds.

Only one thing drives at a time: the joystick is off while automatic mode runs. **Stop** stops
the wheels at once and ends automatic mode, from either tab; so does tapping **Drive**.
Automatic mode also stops if the phone goes quiet for 2 seconds (`AUTO_DEADMAN_S`: lost signal,
page closed, screen locked) or disconnects. Its moves keep `picibot.py`'s front sensor guard, and
it moves at `picibot.py`'s speeds (up to full power for "fast", 0.6 when turning in place), not
the joystick's 0.6 cap.

It needs `VISION_INPUT = "depth"` in `picibot.py` (the page says so if it's set to "photo",
because that would send the camera photo out), the cat detector model, and an OpenAI key in the
environment (`OPENAI_API_KEY`, as for `picibot.py`). Without the key it still searches, but
pauses instead of playing once it finds her. If you start it at boot with systemd, add
`Environment=OPENAI_API_KEY=...` to the service, or `EnvironmentFile=` pointing at a file only
your user can read.

Running the depth model while driving draws a lot of power. If the Pi reports low voltage
(`vcgencmd get_throttled` not `0x0`), use a 5 V 5 A power bank.

**Optional: start it when the Pi boots,** so it's there when you're away. Create
`/etc/systemd/system/picibot-remote.service`:

```ini
[Unit]
Description=PiciBot phone remote
After=network-online.target tailscaled.service

[Service]
User=pi
WorkingDirectory=/home/pi/Documents/picibot
ExecStart=/home/pi/Documents/picibot/venv/bin/python remote.py
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Change `pi` to your user name, then `sudo systemctl enable --now picibot-remote`. Stop it with
`sudo systemctl stop picibot-remote` before running `picibot.py`.

## Tests

```bash
pip install pytest numpy opencv-python-headless onnx onnxruntime aiohttp
pytest
```

They stub out the Pi libraries, so they run anywhere. The `test_*.py` scripts in the repo root
are hardware smoke tests and are not collected.
