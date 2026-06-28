# AI cat robot toy — complete build guide

## Your parts list (for reference)

- Raspberry Pi 5 8GB (RasTech kit: includes case, active cooler, 64GB SD card, 27W power supply)
- Arducam Camera Module 3 Wide (120° manual focus, M12 lens)
- 22-to-22 pin camera cable (for Pi 5)
- OSOYOO FlexiRover 4WD chassis kit (includes 4× TT motors, wheels, Model X motor driver, 18650 battery holder)
- HC-SR04 ultrasonic sensor
- Dupont jumper wires (assorted M-F, F-F)
- Resistors (1kΩ and 2kΩ for voltage divider)
- 2× 18650 rechargeable batteries + charger
- USB-C power bank (for the Pi, any 5V/3A+ phone bank)
- Zip ties, foam tape, standoffs

## Phase 1: Set up the Raspberry Pi on your desk

Do all of this at your desk with a monitor, keyboard, and mouse before touching the robot chassis. The RasTech kit's case and wall power supply are perfect for this phase.

### Step 1: Flash the SD card

The RasTech kit may come with an OS pre-loaded. If so, you can skip this step. If the SD card is blank, or you want a fresh install:

1. On your Mac, download **Raspberry Pi Imager** from https://www.raspberrypi.com/software/
2. Insert the 64GB microSD card into your Mac (you may need a USB adapter)
3. Open Raspberry Pi Imager
4. Click "Choose Device" → select **Raspberry Pi 5**
5. Click "Choose OS" → select **Raspberry Pi OS (64-bit)** (the top recommendation)
6. Click "Choose Storage" → select your SD card
7. Click "Next" — it will ask if you want to customize settings. **Click "Edit Settings"**:
   - Set a hostname (e.g., `picibot`)
   - Set a username and password (e.g., `pi` / your password)
   - Configure your WiFi network name and password
   - Set your locale and timezone
   - Under the "Services" tab, **enable SSH** (this is critical — it's how you'll connect later)
8. Click "Save", then "Yes" to write. Wait for it to finish.

### Step 2: First boot

1. Put the SD card into the Pi 5's card slot (on the underside of the board)
2. Connect a monitor via micro-HDMI, and a USB keyboard/mouse
3. Plug in the RasTech 27W power supply
4. The Pi will boot up. Follow any on-screen setup prompts. It should connect to your WiFi automatically since you configured it in the imager.

### Step 3: Find the Pi's IP address

You need this to SSH into the Pi from your Mac later (and eventually to connect when the robot is running untethered).

On the Pi's desktop, open a terminal and type:

```
hostname -I
```

This will show something like `192.168.1.42`. Write this number down. You can also find it in your router's admin panel under connected devices.

### Step 4: SSH from your Mac

Open Terminal on your Mac and type:

```
ssh pi@192.168.1.42
```

(Replace with your actual username and IP address.)

Type "yes" to accept the fingerprint, then enter your password. You should now see the Pi's command line. This means you can control the Pi remotely — which is how you'll work with it once it's on the robot.

### Step 5: Install dependencies on the Pi

Run these commands over SSH (or in the Pi's terminal):

```bash
# Update everything
sudo apt update && sudo apt upgrade -y

# Install Python tools
sudo apt install -y python3-pip python3-venv python3-picamera2 python3-opencv python3-gpiozero

# Enter the project directory (the picibot repo is already cloned here)
cd ~/Documents/picibot

# Create a virtual environment
python3 -m venv --system-site-packages venv
source venv/bin/activate

# Install the OpenAI Python SDK (for calling GPT vision API)
pip install openai
```

The `--system-site-packages` flag is important — it lets the virtual environment access `picamera2` and `gpiozero` which were installed system-wide.

### Step 6: Test the camera

Plug the Arducam into one of the Pi 5's camera ports using the 22-to-22 pin cable. The connector is a little flap that you pull up gently, slide the cable in (metal contacts facing the board), and push the flap back down.

Then test it:

```bash
# Take a test photo
cd ~/Documents/picibot
rpicam-still -o test.jpg
```

Open `test.jpg` directly on the Pi's desktop (or copy it off with `scp` if you're working
headless). If you see an image, your camera is working. If the image is blurry, gently turn the M12 lens on the Arducam to adjust the focus. For a cat toy robot, focus it so that objects 1-3 feet away are sharp.

### Step 7: Set your API key

```bash
# On the Pi, add your OpenAI API key to your environment
echo 'export OPENAI_API_KEY="sk-your-key-here"' >> ~/.bashrc
source ~/.bashrc
```

### Step 8: Test the vision API

Create a quick test script:

```bash
cd ~/Documents/picibot
source venv/bin/activate
```

Then create `test_vision.py` with Claude Code or a text editor:

```python
import base64
from picamera2 import Picamera2
from openai import OpenAI

client = OpenAI()
camera = Picamera2()
config = camera.create_still_configuration(main={"size": (640, 480)})
camera.configure(config)
camera.start()

# Capture a frame
frame = camera.capture_array()
camera.stop()

# Save it as JPEG
import cv2
_, jpeg_bytes = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
b64_image = base64.b64encode(jpeg_bytes).decode('utf-8')

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe what you see in this image in one sentence."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}}
            ]
        }
    ],
    max_tokens=100
)

print(response.choices[0].message.content)
```

Run it:

```bash
python test_vision.py
```

If you get back a description of whatever the camera is looking at, your full pipeline works: camera → image → API → response. This is the core of the whole project.


## Phase 2: Assemble the chassis

### Step 9: Build the OSOYOO FlexiRover

Follow OSOYOO's included instructions to assemble the chassis. The general process is:

1. Mount the 4 TT motors to the chassis using the provided brackets and screws
2. Attach the 4 wheels to the motor shafts (they press-fit on)
3. Mount the battery holder to the chassis
4. Plug the motor wires into the OSOYOO Model X motor driver board

At this point you should have a rolling chassis with motors, wheels, and a battery holder. Don't put batteries in yet.

### Step 10: Decide on motor control

The OSOYOO Model X motor driver is designed for Arduino. You have two paths:

**Option A: Use the OSOYOO board (easier if it has accessible pins)**

Look at the OSOYOO Model X board. If it has clearly labeled input pins (IN1, IN2, IN3, IN4, ENA, ENB) that you can attach jumper wires to, you can wire those directly to the Pi's GPIO pins. This is the same interface as an L298N.

**Option B: Bypass it and use a standalone L298N (more reliable)**

If the OSOYOO board only has Arduino-style stacking connectors and no easy way to attach jumper wires, buy a standalone L298N module (~$5). Unplug the motors from the OSOYOO board and wire them directly to the L298N.

The rest of this guide assumes you're using either the OSOYOO board's input pins or a standalone L298N — the wiring is the same either way.


## Phase 3: Wiring

### Step 11: Understand the GPIO pins

The Pi 5 has a 40-pin GPIO header. You'll use specific pins to send signals. Here's what you need to connect:

Look at the Pi with the GPIO pins at the top. Pin 1 is top-left. Odd numbers are on the left, even numbers on the right. You can find a full pinout diagram by running `pinout` in the Pi's terminal, or at https://pinout.xyz

### Step 12: Wire the motor driver

Remove the Pi from the RasTech case (you need GPIO access). Connect the following with jumper wires:

```
Pi GPIO pin     →    Motor driver pin     Purpose
-----------          ----------------     -------
GPIO 17 (pin 11) →   IN1                  Left motors forward
GPIO 27 (pin 13) →   IN2                  Left motors backward
GPIO 22 (pin 15) →   IN3                  Right motors forward
GPIO 23 (pin 16) →   IN4                  Right motors backward
GPIO 12 (pin 32) →   ENA                  Left motors speed (PWM)
GPIO 13 (pin 33) →   ENB                  Right motors speed (PWM)
GND (pin 6)      →   GND on motor driver  Common ground (CRITICAL)
```

On the motor driver, connect the motors:
- Left-side two motors wired in parallel → motor driver output A
- Right-side two motors wired in parallel → motor driver output B

Connect the 18650 battery holder's positive wire to the motor driver's 12V/VIN terminal, and the negative wire to the motor driver's GND terminal.

**Important:** The Pi's GND and the motor driver's GND must be connected together. Without this common ground, the signals won't work and you'll get erratic behavior.

### Step 13: Wire the ultrasonic sensor

The HC-SR04 has 4 pins: VCC, Trig, Echo, GND.

```
HC-SR04 pin    →    Connection                    Purpose
-----------         ----------                    -------
VCC            →    Pi 5V (pin 2)                 Power the sensor
GND            →    Pi GND (pin 9)                Ground
Trig           →    GPIO 24 (pin 18)              Pi tells sensor to ping
Echo           →    1kΩ resistor → GPIO 25 (pin 22)  Sensor returns distance
```

**The voltage divider on the Echo pin:**

The Echo pin outputs 5V, but the Pi's GPIO pins only tolerate 3.3V. You need a voltage divider:

```
Echo pin ——→ [1kΩ resistor] ——→ junction ——→ GPIO 25 (pin 22)
                                    |
                                [2kΩ resistor]
                                    |
                                   GND
```

This drops the 5V to ~3.3V. If you don't have a 2kΩ resistor, two 1kΩ resistors in series work the same way.

### Step 14: Mount the camera

Attach the Arducam to the front of the chassis, facing forward. Use foam tape, a zip tie, or one of the chassis's mounting holes if they line up. Connect it to the Pi 5's camera port with the 22-to-22 pin cable.

The camera should be angled slightly downward (maybe 10-15 degrees) so it can see the floor a few feet ahead. A cat on the floor 3-6 feet away should be roughly centered in the frame.

### Step 15: Mount the Pi and sensor

Mount the Raspberry Pi on the upper deck of the chassis using M2.5 standoffs or foam tape. Route the camera cable so it doesn't snag on the wheels.

Mount the HC-SR04 on the front of the chassis, facing forward. Double-sided foam tape works well. It should point straight ahead at roughly bumper height.

Mount the power bank wherever it fits — usually on top of or beside the Pi. Secure it with a zip tie or foam tape. Connect it to the Pi's USB-C port.

### Step 16: Attach a cat toy

Tape a feather wand, crinkly ribbon, or dangling string to the back of the robot. This is the single most important thing for keeping your cat interested. The robot's movement makes the toy dance — cats care about the trailing thing, not the robot.


## Phase 4: Software

### Step 17: Use Claude Code on the Raspberry Pi

This is where Claude Code becomes really useful. I run it **directly on the Pi**, so the
scripts are written and edited right where they'll run — no copying back and forth from a Mac.

Get into the Pi (either SSH in from your Mac, or use the Pi's own terminal):

```bash
# From your Mac, SSH into the Pi
ssh adrianbotta@192.168.1.42
```

Claude Code is installed on the Pi as a global npm package (it needs Node.js + npm, which
come from the Raspberry Pi OS repositories):

```bash
# On the Pi: install Node.js + npm if you don't have them
sudo apt install -y nodejs npm

# Install Claude Code (this build used @anthropic-ai/claude-code 2.x on Node v22)
sudo npm install -g @anthropic-ai/claude-code

# Start Claude Code inside the project
cd ~/Documents/picibot
claude
```

Now you can have Claude Code write, debug, and iterate on the Python scripts in place. Since
everything lives on the Pi, there's no Mac↔Pi sync step.

If you ever do want to move a file between the Pi and your Mac, `scp` still works (same as the
camera-photo example back in Step 6), e.g. `scp adrianbotta@192.168.1.42:~/Documents/picibot/picibot.py ./`.

### Step 18: The motor control module

Create `motors.py` on the Pi at `~/Documents/picibot/motors.py`:

```python
from gpiozero import Motor, PWMOutputDevice
import time

# Left motors (connected in parallel)
left_motor = Motor(forward=17, backward=27)
left_speed = PWMOutputDevice(12)

# Right motors (connected in parallel)
right_motor = Motor(forward=22, backward=23)
right_speed = PWMOutputDevice(13)


def set_speed(speed=1.0):
    """Set motor speed from 0.0 to 1.0"""
    left_speed.value = speed
    right_speed.value = speed


def forward(speed=1.0, duration=None):
    set_speed(speed)
    left_motor.forward()
    right_motor.forward()
    if duration:
        time.sleep(duration)
        stop()


def backward(speed=1.0, duration=None):
    set_speed(speed)
    left_motor.backward()
    right_motor.backward()
    if duration:
        time.sleep(duration)
        stop()


def turn_left(speed=0.8, duration=None):
    set_speed(speed)
    left_motor.backward()
    right_motor.forward()
    if duration:
        time.sleep(duration)
        stop()


def turn_right(speed=0.8, duration=None):
    set_speed(speed)
    left_motor.forward()
    right_motor.backward()
    if duration:
        time.sleep(duration)
        stop()


def spin(speed=1.0, duration=0.5):
    """Quick spin — good for exciting a cat"""
    turn_left(speed, duration)


def zigzag(speed=1.0, duration=2.0):
    """Erratic zigzag movement"""
    end_time = time.time() + duration
    while time.time() < end_time:
        set_speed(speed)
        left_motor.forward()
        right_motor.forward()
        left_speed.value = 1.0
        right_speed.value = 0.4
        time.sleep(0.3)
        left_speed.value = 0.4
        right_speed.value = 1.0
        time.sleep(0.3)
    stop()


def stop():
    left_motor.stop()
    right_motor.stop()
```

### Step 19: The ultrasonic sensor module

Create `sensor.py`:

```python
from gpiozero import DistanceSensor

# HC-SR04 wired to GPIO 24 (trigger) and GPIO 25 (echo)
sensor = DistanceSensor(echo=25, trigger=24, max_distance=3)


def get_distance_cm():
    """Returns distance to nearest object in centimeters"""
    try:
        return sensor.distance * 100
    except Exception:
        return 999  # sensor error, assume nothing ahead


def is_obstacle_close(threshold_cm=15):
    """Returns True if something is within threshold_cm"""
    return get_distance_cm() < threshold_cm
```

### Step 20: The main brain — picibot.py

This is the core loop. It captures a frame, sends it to the vision API, parses the response, and drives the motors.

Create `picibot.py`:

```python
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
```

### Step 21: Test the motors (without the AI)

Before running the full brain, test that the motors work. Create a quick test script `test_motors.py`:

```python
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
```

Put the robot on the floor (or prop it up so the wheels spin freely) and run:

```bash
cd ~/Documents/picibot
source venv/bin/activate
python test_motors.py
```

If a motor spins the wrong direction, swap the two wires for that motor on the motor driver.

### Step 22: Test the ultrasonic sensor

Create `test_sensor.py`:

```python
from sensor import get_distance_cm
import time

for i in range(20):
    d = get_distance_cm()
    print(f"Distance: {d:.1f} cm")
    time.sleep(0.5)
```

Put your hand in front of the sensor and verify the numbers change.


## Phase 5: Run it

### Step 23: Launch the picibot

1. Make sure the 18650 batteries are in the chassis battery holder
2. Connect the power bank to the Pi via USB-C
3. Wait for the Pi to boot (about 30 seconds)
4. SSH in from your Mac: `ssh pi@192.168.1.42`
5. Run:

```bash
cd ~/Documents/picibot
source venv/bin/activate
python picibot.py
```

6. Place the robot on the floor and introduce your cat
7. Watch the terminal output on your Mac to see what the AI is thinking
8. Press Ctrl+C to stop at any time

### Step 24: Run it headlessly (without SSH)

Once everything works, you can set the script to run automatically when the Pi boots, so you just flip the power switch and go:

```bash
# Create a systemd service
sudo nano /etc/systemd/system/picibot.service
```

Paste this:

```
[Unit]
Description=PiciBot AI Cat Toy
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=adrianbotta
WorkingDirectory=/home/adrianbotta/Documents/picibot
Environment=OPENAI_API_KEY=sk-your-key-here
ExecStart=/home/adrianbotta/Documents/picibot/venv/bin/python picibot.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Then enable it:

```bash
sudo systemctl enable picibot.service

# Start it now without rebooting
sudo systemctl start picibot.service

# Check if it's running
sudo systemctl status picibot.service

# View live logs
journalctl -u picibot.service -f
```

Now the robot starts automatically whenever it powers on.


## Troubleshooting

**Motors don't spin:**
- Check that 18650 batteries are charged and inserted correctly
- Check that the Pi GND is connected to the motor driver GND
- Make sure the ENA/ENB jumpers on the L298N are removed (you're controlling them via PWM from the Pi)

**Motors spin the wrong direction:**
- Swap the two wires for that motor on the motor driver output terminals

**Camera not detected:**
- Make sure you're using the 22-to-22 pin cable, not the 15-to-22 pin cable
- Check that the cable is fully seated and the connector flap is pressed down
- Try the other camera port on the Pi 5 (it has two)

**"Low voltage" warning on Pi:**
- Your power bank may not supply enough current
- Try a different power bank, or add `usb_max_current_enable=1` to `/boot/firmware/config.txt`

**Ultrasonic sensor always reads 999:**
- Check wiring, especially the voltage divider
- Make sure VCC is connected to 5V (not 3.3V — the sensor needs 5V to work)

**AI returns garbage or errors:**
- Check that your API key is set: `echo $OPENAI_API_KEY`
- Check your internet connection: `ping google.com`
- The model name may have changed — check OpenAI's current model list

**Robot crashes into walls:**
- Lower `OBSTACLE_THRESHOLD_CM` in picibot.py (try 20 or 25)
- Make sure the ultrasonic sensor is pointed straight ahead and not angled

**Cat ignores robot:**
- Attach a feather or crinkly ribbon to the back — this is critical
- Try running it on hard floor first (carpet muffles the sound)
- Some cats need a few sessions to get interested
- Try running it during your cat's active hours (dawn/dusk)
