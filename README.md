# PiciBot 🐱🤖

An AI-powered cat toy: a small wheeled robot that watches the world through a camera,
asks a vision model what to do, and drives around unpredictably to keep a cat entertained.

It runs on a Raspberry Pi 5. Every few seconds it captures a frame, sends it to a vision
model, and the model replies with a movement (dart away, spin, zigzag, creep closer…) based
on whether it sees a cat — and how close. An ultrasonic sensor stops it from driving into walls.

## How it works

```
                ┌─────────────────────── Raspberry Pi 5 ───────────────────────┐
   camera ─────▶│ capture frame ──▶ OpenAI vision (gpt-4.1-mini) ──▶ JSON action │
   (Arducam)    │        ▲                                              │        │
                │        │                                              ▼        │
  HC-SR04 ─────▶│  obstacle check ──────────────────────────────▶  drive motors │
  (distance)    └───────────────────────────────────────────────────────┬───────┘
                                                                         ▼
                                                          motor driver ▶ 4WD chassis
```

1. **See** — grab a camera frame (`picamera2` + OpenCV).
2. **Think** — send the frame to the vision model with a prompt to behave like a skittish
   cat toy; get back a JSON action (`forward`, `spin`, `zigzag`, `pause`, …).
3. **Act** — translate that into GPIO motor commands.
4. **Stay safe** — an ultrasonic sensor triggers a back-up-and-turn if something's too close.

## Hardware

- Raspberry Pi 5 (8GB)
- Arducam Camera Module 3 Wide (120°)
- OSOYOO FlexiRover 4WD chassis + motor driver (L298N-style)
- HC-SR04 ultrasonic distance sensor
- 2× 18650 batteries (motors) + USB-C power bank (Pi)

Full parts list, wiring, and GPIO pinout are in [`docs/picibot-design.md`](docs/picibot-design.md).

## Repo layout

| File | Purpose |
|------|---------|
| `picibot.py` | Main loop: see → think → act |
| `motors.py` | Motor control (forward, turn, spin, zigzag, stop) |
| `sensor.py` | HC-SR04 distance + obstacle helpers |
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
pip install openai
export OPENAI_API_KEY="sk-..."                 # the vision model key
```

## Running

```bash
source venv/bin/activate
python test_vision.py     # confirm camera + API work
python test_motors.py     # confirm wiring (chassis required)
python picibot.py         # the real thing — Ctrl+C to stop
```

> **Status:** software is written and the camera→vision pipeline is tested. Motor and sensor
> code is ready but untested pending the chassis build.
