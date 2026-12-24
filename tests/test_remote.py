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
    def __init__(self, distance=100.0, make_frame=None):
        self.calls = []
        self.distance = distance
        self.remote = remote.Remote(drive_fn=lambda l, r: self.calls.append((l, r)),
                                    read_distance=lambda: self.distance, make_frame=make_frame)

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
