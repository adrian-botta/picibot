"""Drive picibot from your phone, from anywhere, seeing only the depth map.

    python remote.py              # then open the robot's Tailscale address on your phone

The phone gets a joystick and a live depth view. The camera photo is turned into a depth map
on the Pi and dropped; only the coloured depth image is sent, and nothing is saved.

How it stays private (setup steps are in the README, "Phone remote"):
  - It listens on 127.0.0.1 only, so nothing on your home network can reach it, and no
    router ports are opened. `tailscale serve` passes it on, over HTTPS, to the devices
    signed in to your own Tailscale account, and nobody else.
  - The drive connection is refused unless it comes from this page (the Origin check), so a
    website you visit on your phone can't drive the robot behind your back.
  - One phone drives at a time; a second one is turned away until the first disconnects.

How it stays safe:
  - The phone sends the joystick position 10 times a second. If nothing arrives for
    DEADMAN_S (the phone loses signal, the page closes, the screen locks), the wheels stop.
  - Speed is capped at MAX_SPEED.
  - The front distance sensor stops any forward move at OBSTACLE_THRESHOLD_CM, and a failed
    reading counts as an obstacle. Backing up and turning on the spot still work.

Don't run it at the same time as picibot.py: both drive the same motors.
"""
import argparse
import asyncio
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

from aiohttp import WSMsgType, web

import motors
from sensor import get_distance_cm

HOST = "127.0.0.1"          # keep it local; `tailscale serve` is what makes it reachable
PORT = 8080

MAX_SPEED = 0.6             # top motor power (0..1). Floor tests ran at 0.3
MIN_SPEED = 0.25            # power at the first nudge of the stick; below about this the wheels don't turn
TURN_GAIN = 0.6             # how hard sideways on the stick turns (1 = full spin at the edge)
DEADZONE = 0.08             # stick movements smaller than this count as zero
DEADMAN_S = 0.5             # stop if no joystick message for this long
OBSTACLE_THRESHOLD_CM = 15  # same as picibot.py
CONTROL_HZ = 20             # how often the motors and the distance sensor are updated
STATUS_HZ = 4               # how often the phone gets the distance and "blocked" state

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "remote.html")


def mix(x, y):
    """Joystick (x: right, y: forward, each -1..1) -> (left, right) side speeds, each -1..1."""
    left, right = y + TURN_GAIN * x, y - TURN_GAIN * x
    biggest = max(1.0, abs(left), abs(right))
    return left / biggest, right / biggest


def to_power(v):
    """Side speed -1..1 -> motor power: 0 inside the deadzone, otherwise MIN_SPEED..MAX_SPEED
    with the same sign."""
    if abs(v) < DEADZONE:
        return 0.0
    power = MIN_SPEED + (MAX_SPEED - MIN_SPEED) * (abs(v) - DEADZONE) / (1 - DEADZONE)
    return math.copysign(min(power, MAX_SPEED), v)


class Drive:
    """Who's driving, what they last asked for, and what the motors should do now."""

    def __init__(self):
        self.owner = None
        self.x = self.y = 0.0
        self.last_command = float("-inf")

    def claim(self, who):
        """Take the controls if nobody has them. Returns False if someone else does."""
        if self.owner is not None and self.owner is not who:
            return False
        self.owner = who
        return True

    def release(self, who):
        if self.owner is who:
            self.owner = None
            self.x = self.y = 0.0
            self.last_command = float("-inf")

    def command(self, who, x, y, now):
        """A joystick position from `who`. Ignored unless they hold the controls."""
        if who is not self.owner:
            return
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        self.x = min(max(x, -1.0), 1.0)
        self.y = min(max(y, -1.0), 1.0)
        self.last_command = now

    def output(self, now, obstacle):
        """(left power, right power, blocked). blocked = a forward move was refused because of
        an obstacle (or a failed distance reading)."""
        if self.owner is None or now - self.last_command > DEADMAN_S:
            return 0.0, 0.0, False
        left, right = (to_power(v) for v in mix(self.x, self.y))
        if obstacle and left + right > 0:
            return 0.0, 0.0, True
        return left, right, False


def same_origin(request, own_names=()):
    """True if the request comes from a page served by this server.

    Browsers always send Origin on WebSocket connections and pages can't fake it, so this keeps
    other websites open on your phone from connecting. Behind `tailscale serve` the Host header
    may be rewritten, so the Pi's own Tailscale name (`own_names`) counts too."""
    origin = request.headers.get("Origin")
    if not origin:
        return False
    origin_host = origin.split("://", 1)[-1]
    hosts = {request.host, request.headers.get("X-Forwarded-Host"), *own_names}
    return origin_host in hosts


def tailscale_name():
    """This machine's Tailscale name (e.g. "picibot.tail1234.ts.net"), or None."""
    import subprocess
    try:
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True,
                             text=True, timeout=5, check=True).stdout
        return json.loads(out)["Self"]["DNSName"].rstrip(".") or None
    except Exception:
        return None


class Remote:
    """The web server. `drive_fn(left, right)` runs the motors, `read_distance()` gives cm or
    None, `make_frame()` (optional) returns one depth image as JPEG bytes."""

    def __init__(self, drive_fn=motors.drive, read_distance=get_distance_cm, make_frame=None,
                 clock=time.monotonic, own_names=()):
        self.drive = Drive()
        self.own_names = tuple(own_names)
        self.drive_fn = drive_fn
        self.read_distance = read_distance
        self.make_frame = make_frame
        self.clock = clock
        self.distance = None
        self.blocked = False
        # One thread: the camera and the depth model are only ever used one frame at a time
        self.frames = ThreadPoolExecutor(max_workers=1)

    def app(self):
        app = web.Application()
        app.router.add_get("/", self.page)
        app.router.add_get("/ws", self.websocket)
        app.cleanup_ctx.append(self._control_task)
        return app

    async def _control_task(self, app):
        task = asyncio.create_task(self.control_loop())
        yield
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self.frames.shutdown(wait=False, cancel_futures=True)

    async def control_loop(self):
        """Update the motors CONTROL_HZ times a second. Never waits on the network, so a slow
        phone connection can't keep the wheels turning."""
        last = None
        try:
            while True:
                self.distance = self.read_distance()
                obstacle = self.distance is None or self.distance < OBSTACLE_THRESHOLD_CM
                left, right, self.blocked = self.drive.output(self.clock(), obstacle)
                if (left, right) != last:
                    self.drive_fn(left, right)
                    last = left, right
                await asyncio.sleep(1 / CONTROL_HZ)
        finally:
            self.drive_fn(0.0, 0.0)

    async def page(self, request):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    async def websocket(self, request):
        if not same_origin(request, self.own_names):
            return web.Response(status=403, text="Open the remote page to drive.")
        # heartbeat: a phone that drops off without closing is noticed within a few seconds,
        # so it doesn't keep the controls
        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=4096)
        await ws.prepare(request)
        if not self.drive.claim(ws):
            await ws.send_json({"type": "busy"})
            await ws.close()
            return ws
        print("📱 Phone connected")
        senders = [asyncio.create_task(self._send_status(ws))]
        if self.make_frame is not None:
            senders.append(asyncio.create_task(self._send_video(ws)))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                    self.drive.command(ws, data["x"], data["y"], self.clock())
                except (ValueError, KeyError, TypeError):
                    pass
        finally:
            self.drive.release(ws)
            for task in senders:
                task.cancel()
            print("📱 Phone disconnected, stopped")
        return ws

    async def _send_status(self, ws):
        while not ws.closed:
            await ws.send_json({
                "type": "status",
                "distance_cm": None if self.distance is None else round(self.distance),
                "blocked": self.blocked,
            })
            await asyncio.sleep(1 / STATUS_HZ)

    async def _send_video(self, ws):
        loop = asyncio.get_running_loop()
        while not ws.closed:
            try:
                jpeg = await loop.run_in_executor(self.frames, self.make_frame)
            except Exception as e:  # a bad frame shouldn't end the drive
                print(f"Depth frame failed: {e}")
                await asyncio.sleep(1)
                continue
            await ws.send_bytes(jpeg)


def open_depth_view():
    """Start the camera and the depth model. Returns (make_frame, camera)."""
    import cv2
    from libcamera import Transform
    from picamera2 import Picamera2

    import picibot  # for its depth and camera settings (importing starts no hardware)
    from depth import DepthEstimator, depth_to_jpeg

    print("Loading depth model...")
    estimator = DepthEstimator(picibot.DEPTH_BACKEND, picibot.DEPTH_MODEL,
                               input_width=picibot.DEPTH_INPUT_WIDTH)
    camera = Picamera2()
    camera.configure(camera.create_still_configuration(
        main={"size": (640, 480)}, transform=Transform(hflip=1, vflip=1)))  # camera is mounted upside down
    camera.start()
    time.sleep(1)

    def make_frame():
        frame = camera.capture_array()
        depth = estimator.predict(frame)
        del frame  # the photo goes no further than this function
        return depth_to_jpeg(depth, width=picibot.DEPTH_IMAGE_WIDTH,
                             colormap=cv2.COLORMAP_INFERNO, gamma=picibot.DEPTH_GAMMA)

    return make_frame, camera


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", default=HOST,
                        help="address to listen on (default 127.0.0.1, for `tailscale serve`)")
    parser.add_argument("--no-camera", action="store_true", help="drive only, no depth view")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"⚠️  Listening on {args.host}: any device that can reach that address can open "
              "the page. 127.0.0.1 with `tailscale serve` is the private setup.")

    make_frame, camera = (None, None) if args.no_camera else open_depth_view()
    name = tailscale_name()
    remote = Remote(make_frame=make_frame, own_names=[name] if name else [])
    where = f"https://{name}" if name else "this Pi's Tailscale address (see README)"
    print(f"Remote ready on {args.host}:{args.port}. On your phone, open {where}. Ctrl+C to stop.")
    try:
        web.run_app(remote.app(), host=args.host, port=args.port, print=None)
    finally:
        motors.stop()
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()
