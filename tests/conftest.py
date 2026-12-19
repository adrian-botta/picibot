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
    def __init__(self, echo=None, trigger=None, max_distance=1):
        self.reading = 1.0
        self.fail = False

    @property
    def distance(self):
        if self.fail:
            raise RuntimeError("no echo")
        return self.reading


gpiozero = types.ModuleType("gpiozero")
gpiozero.Motor = FakeMotor
gpiozero.PWMOutputDevice = FakePWM
gpiozero.DistanceSensor = FakeDistanceSensor
sys.modules.setdefault("gpiozero", gpiozero)

picamera2 = types.ModuleType("picamera2")
picamera2.Picamera2 = object
sys.modules.setdefault("picamera2", picamera2)

openai = types.ModuleType("openai")
openai.OpenAI = object
sys.modules.setdefault("openai", openai)
