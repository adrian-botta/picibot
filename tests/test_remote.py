import asyncio
import json

import pytest

pytest.importorskip("aiohttp")
from aiohttp import WSMsgType  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

import remote  # noqa: E402
from remote import Drive, mix, to_power  # noqa: E402

ME, OTHER = object(), object()


def test_mix_straight_and_spin():
    assert mix(0, 1) == (1, 1)
    assert mix(0, -1) == (-1, -1)
    left, right = mix(1, 0)
    assert left > 0 > right and left == -right


def test_mix_stays_in_range():
    for x in (-1, -0.5, 0, 0.5, 1):
        for y in (-1, -0.5, 0, 0.5, 1):
            assert all(-1 <= v <= 1 for v in mix(x, y))


def test_to_power_deadzone_floor_and_cap():
    assert to_power(0.0) == 0.0
    assert to_power(remote.DEADZONE / 2) == 0.0
    assert to_power(0.2) >= remote.MIN_SPEED
    assert to_power(1.0) == remote.MAX_SPEED
    assert to_power(-1.0) == -remote.MAX_SPEED


def test_nobody_driving_means_stopped():
    assert Drive().output(now=0, obstacle=False) == (0, 0, False)


def test_deadman_stops_when_commands_stop():
    d = Drive()
    d.claim(ME)
    d.command(ME, 0, 1, now=10.0)
    assert d.output(now=10.0 + remote.DEADMAN_S * 0.8, obstacle=False)[0] == remote.MAX_SPEED
    assert d.output(now=10.0 + remote.DEADMAN_S * 1.2, obstacle=False) == (0, 0, False)


def test_obstacle_blocks_forward_but_not_back_or_spin():
    d = Drive()
    d.claim(ME)
    d.command(ME, 0, 1, now=0)
    assert d.output(now=0, obstacle=True) == (0, 0, True)
    d.command(ME, 0.3, 1, now=0)   # forward arc is still forward
    assert d.output(now=0, obstacle=True) == (0, 0, True)
    d.command(ME, 0, -1, now=0)
    assert d.output(now=0, obstacle=True)[:2] == (-remote.MAX_SPEED, -remote.MAX_SPEED)
    d.command(ME, 1, 0, now=0)
    left, right, blocked = d.output(now=0, obstacle=True)
    assert left > 0 > right and not blocked


def test_one_controller_at_a_time():
    d = Drive()
    assert d.claim(ME)
    assert not d.claim(OTHER)
    d.command(OTHER, 0, 1, now=0)       # ignored
    assert d.output(now=0, obstacle=False) == (0, 0, False)
    d.release(OTHER)                    # not theirs to release
    assert d.owner is ME
    d.release(ME)
    assert d.claim(OTHER)


def test_release_stops_even_with_fresh_command():
    d = Drive()
    d.claim(ME)
    d.command(ME, 0, 1, now=0)
    d.release(ME)
    d.claim(OTHER)
    assert d.output(now=0, obstacle=False) == (0, 0, False)


def test_bad_values_are_ignored_or_clamped():
    d = Drive()
    d.claim(ME)
    d.command(ME, "nan", 1, now=0)
    d.command(ME, None, 1, now=0)
    assert d.output(now=0, obstacle=False) == (0, 0, False)
    d.command(ME, 0, 50, now=0)
    assert d.y == 1.0


# ── The server, with fake motors, sensor and camera ──────

class Rig:
    def __init__(self, distance=100.0, make_frame=None, autopilot=None, auto_frame=None,
                 auto_note=None):
        self.calls = []
        self.distance = distance
        self.remote = remote.Remote(drive_fn=lambda l, r: self.calls.append((l, r)),
                                    read_distance=lambda: self.distance, make_frame=make_frame,
                                    autopilot=autopilot, auto_frame=auto_frame,
                                    auto_note=auto_note)

    @property
    def motors(self):
        return self.calls[-1] if self.calls else (0.0, 0.0)


def run(test):
    async def go():
        rig = test.rig
        async with TestClient(TestServer(rig.remote.app())) as client:
            await test(client, rig)
    asyncio.run(go())


def origin(client):
    return {"Origin": f"http://{client.host}:{client.port}"}


def test_server_drives_then_stops_on_disconnect():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"x": 0, "y": 1}))
        await asyncio.sleep(0.15)
        assert rig.motors == (remote.MAX_SPEED, remote.MAX_SPEED)
        await ws.close()
        await asyncio.sleep(0.15)
        assert rig.motors == (0.0, 0.0)
    test.rig = Rig()
    run(test)


def test_server_deadman_stops_a_silent_phone():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"x": 0, "y": 1}))
        await asyncio.sleep(0.15)
        assert rig.motors != (0.0, 0.0)
        await asyncio.sleep(remote.DEADMAN_S + 0.15)  # connection still open, but no commands
        assert rig.motors == (0.0, 0.0)
        await ws.close()
    test.rig = Rig()
    run(test)


def test_server_obstacle_stop_and_status():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"x": 0, "y": 1}))
        await asyncio.sleep(0.15)
        assert rig.motors == (0.0, 0.0)
        status = None
        while status is None or not status.get("blocked"):
            msg = await ws.receive(timeout=2)
            status = json.loads(msg.data)
        assert status["distance_cm"] == 10
        await ws.close()
    test.rig = Rig(distance=10.0)
    run(test)


def test_server_second_phone_is_turned_away():
    async def test(client, rig):
        first = await client.ws_connect("/ws", headers=origin(client))
        second = await client.ws_connect("/ws", headers=origin(client))
        msg = await second.receive(timeout=2)
        assert json.loads(msg.data) == {"type": "busy"}
        await second.send_str(json.dumps({"x": 0, "y": 1}))
        await asyncio.sleep(0.15)
        assert rig.motors == (0.0, 0.0)
        await first.close()
        await second.close()
    test.rig = Rig()
    run(test)


def test_server_refuses_other_websites():
    async def test(client, rig):
        for headers in ({"Origin": "https://evil.example"}, {}):
            resp = await client.get("/ws", headers={**headers, "Connection": "Upgrade",
                                                    "Upgrade": "websocket",
                                                    "Sec-WebSocket-Version": "13",
                                                    "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="})
            assert resp.status == 403
    test.rig = Rig()
    run(test)


def test_tailscale_name_counts_as_same_origin():
    class Req:
        host = "127.0.0.1:8080"
        headers = {"Origin": "https://picibot.tail1234.ts.net"}
    assert not remote.same_origin(Req)
    assert remote.same_origin(Req, ["picibot.tail1234.ts.net"])


def test_server_sends_depth_frames_as_binary():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        while True:
            msg = await ws.receive(timeout=2)
            if msg.type == WSMsgType.BINARY:
                break
        assert msg.data == b"\xff\xd8fake-jpeg"
        await ws.close()
    test.rig = Rig(make_frame=lambda: b"\xff\xd8fake-jpeg")
    run(test)


def test_page_is_served():
    async def test(client, rig):
        resp = await client.get("/")
        assert resp.status == 200
        assert "PiciBot remote" in await resp.text()
    test.rig = Rig()
    run(test)


# ── Automatic mode from the phone ────────────────────────

class FakePilot:
    """Stands in for autopilot.Autopilot: says what it's doing and "drives" until stopped."""
    runs = []

    def __init__(self, gate, report):
        self.gate, self.report = gate, report
        self.moves = 0
        FakePilot.runs.append(self)

    def run(self):
        from autopilot import Stopped
        self.report({"kind": "phase", "mode": "search", "text": "Exploring",
                     "plan": "Head for open floor"})
        try:
            while True:
                self.gate.check()
                self.moves += 1
                self.gate.sleep(0.02)
        except Stopped:
            self.report({"kind": "phase", "mode": "off", "text": "Stopped"})


async def status_where(ws, ok, timeout=2.0):
    """Read status messages until ok(status) is true."""
    end = asyncio.get_running_loop().time() + timeout
    while True:
        left = end - asyncio.get_running_loop().time()
        msg = await ws.receive(timeout=max(left, 0.01))
        if msg.type == WSMsgType.TEXT:
            data = json.loads(msg.data)
            if data.get("type") == "status" and ok(data):
                return data


def test_auto_mode_drives_alone_shows_its_thoughts_and_stop_ends_it():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"type": "auto", "on": True}))
        status = await status_where(ws, lambda s: s["mode"] == "auto" and "phase" in s["now"])
        assert status["now"]["phase"]["text"] == "Exploring"
        assert any(e["text"] == "Exploring" for e in status["events"])
        # The joystick is ignored while automatic mode drives
        await ws.send_str(json.dumps({"x": 0, "y": 1}))
        await asyncio.sleep(0.15)
        assert (remote.MAX_SPEED, remote.MAX_SPEED) not in rig.calls
        assert FakePilot.runs[-1].moves > 0
        # Stop: wheels stop at once and the run ends
        before = len(rig.calls)
        await ws.send_str(json.dumps({"type": "stop"}))
        status = await status_where(ws, lambda s: s["mode"] == "manual")
        assert rig.calls[before] == (0.0, 0.0)
        assert status["now"]["phase"]["text"] == "Stopped"
        # And the joystick drives again
        await ws.send_str(json.dumps({"x": 0, "y": 1}))
        await asyncio.sleep(0.15)
        assert rig.motors == (remote.MAX_SPEED, remote.MAX_SPEED)
        await ws.close()
    test.rig = Rig(autopilot=FakePilot)
    run(test)


def test_switching_to_the_joystick_stops_auto_mode():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"type": "auto", "on": True}))
        await status_where(ws, lambda s: s["mode"] == "auto")
        await ws.send_str(json.dumps({"type": "auto", "on": False}))
        await status_where(ws, lambda s: s["mode"] == "manual")
        await ws.close()
    test.rig = Rig(autopilot=FakePilot)
    run(test)


def test_auto_mode_stops_when_the_phone_goes_quiet():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"type": "auto", "on": True}))
        await status_where(ws, lambda s: s["mode"] == "auto")
        await asyncio.sleep(remote.AUTO_DEADMAN_S + 0.3)  # no messages from the phone
        assert rig.remote.mode() == "manual"
        assert "Lost touch" in rig.remote.thoughts.now()["safety"]["text"]
        await ws.close()
    test.rig = Rig(autopilot=FakePilot)
    run(test)


def test_auto_mode_stops_when_the_phone_disconnects():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"type": "auto", "on": True}))
        await status_where(ws, lambda s: s["mode"] == "auto")
        await ws.close()
        await asyncio.sleep(0.2)
        assert rig.remote.mode() == "manual"
        assert rig.motors == (0.0, 0.0)
    test.rig = Rig(autopilot=FakePilot)
    run(test)


def test_auto_mode_unavailable_says_why():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"type": "auto", "on": True}))
        await asyncio.sleep(0.15)
        status = await status_where(ws, lambda s: True)
        assert status["mode"] == "manual" and status["auto_ready"] is False
        assert status["auto_note"] == "needs the camera"
        await ws.close()
    test.rig = Rig(auto_note="needs the camera")
    run(test)


def test_auto_mode_view_shows_its_own_depth_maps():
    async def test(client, rig):
        ws = await client.ws_connect("/ws", headers=origin(client))
        await ws.send_str(json.dumps({"type": "auto", "on": True}))
        await status_where(ws, lambda s: s["mode"] == "auto")
        while True:
            msg = await ws.receive(timeout=2)
            if msg.type == WSMsgType.BINARY and msg.data == b"auto-depth":
                break
        await ws.close()
    test.rig = Rig(make_frame=lambda: b"view-depth", auto_frame=lambda: b"auto-depth",
                   autopilot=FakePilot)
    run(test)
