"""Stand-ins for the Pi-only libraries so the logic can be tested on any computer."""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakeMotor:
    def __init__(self, forward=None, backward=None):
        self.state = "stopped"
        self.log = []

    def forward(self):
        self.state = "forward"
        self.log.append("forward")

    def backward(self):
        self.state = "backward"
        self.log.append("backward")

    def stop(self):
        self.state = "stopped"
        self.log.append("stop")


class FakePWM:
    def __init__(self, pin):
        self.value = 0.0


class FakeDistanceSensor:
    def __init__(self, echo=None, trigger=None, max_distance=1, queue_len=9, partial=False):
        self.reading = 1.0
        self.fail = False
        self.no_echo = False
        self._last = 0.0

    def _read(self):
        return None if self.no_echo else self.reading

    @property
    def distance(self):
        if self.fail:
            raise RuntimeError("no echo")
        # Like gpiozero: a failed measurement is skipped and the old distance stays
        value = self._read()
        if value is not None:
            self._last = value
        return self._last


gpiozero = types.ModuleType("gpiozero")
gpiozero.Motor = FakeMotor
gpiozero.PWMOutputDevice = FakePWM
gpiozero.DistanceSensor = FakeDistanceSensor
sys.modules.setdefault("gpiozero", gpiozero)

picamera2 = types.ModuleType("picamera2")
picamera2.Picamera2 = object
sys.modules.setdefault("picamera2", picamera2)

libcamera = types.ModuleType("libcamera")
libcamera.Transform = object
sys.modules.setdefault("libcamera", libcamera)

openai = types.ModuleType("openai")
openai.OpenAI = object
sys.modules.setdefault("openai", openai)
