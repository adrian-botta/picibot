"""Layer 3 of docs/architecture-v2.md: pick a steering arc toward a target, around obstacles.

Pure logic, no hardware, so it can be tested now. It isn't wired into
picibot.py yet: its output, (target_heading, target_speed), is meant for the
Layer 4 microcontroller, which hasn't been chosen or built.

Angles are degrees relative to the robot's current heading, + = right,
matching cat_detector.bearing_deg.
"""

from dataclasses import dataclass


@dataclass
class Command:
    target_heading_deg: float
    target_speed: float  # 0..max_speed


def candidate_arcs(n=7, spread_deg=45.0):
    """n headings evenly spread across ±spread_deg."""
    if n == 1:
        return [0.0]
    step = 2 * spread_deg / (n - 1)
    return [-spread_deg + i * step for i in range(n)]


def sector_for(heading_deg, n_sectors, fov_deg):
    """Index of the sector (left to right across the camera's view) a heading points into,
    or None if it's outside the view."""
    half = fov_deg / 2
    if not -half <= heading_deg <= half:
        return None
    i = int((heading_deg + half) / fov_deg * n_sectors)
    return min(i, n_sectors - 1)


def speed_for(heading_deg, max_speed, spread_deg, nearest_cm=None, stop_cm=15.0, slow_cm=60.0):
    """Slow down for sharp turns and for close obstacles."""
    turn_factor = 1.0 - 0.5 * min(abs(heading_deg) / spread_deg, 1.0)
    distance_factor = 1.0
    if nearest_cm is not None:
        if nearest_cm <= stop_cm:
            return 0.0
        distance_factor = min((nearest_cm - stop_cm) / (slow_cm - stop_cm), 1.0)
    return max_speed * turn_factor * distance_factor


def choose(target_bearing_deg, blocked_sectors, fov_deg=102.0, n_arcs=7, spread_deg=45.0,
           max_speed=1.0, nearest_cm=None, stop_cm=15.0, slow_cm=60.0):
    """Best arc toward the target that doesn't head into a blocked sector.

    blocked_sectors: list of bools, left to right across the camera's view
                     (from the depth map or other sensors). Empty = nothing known blocked.
    nearest_cm:      front distance sensor reading; None if unknown.
    Returns a Command, or None if every arc is blocked (caller should stop or turn in place).
    """
    best = None
    for heading in candidate_arcs(n_arcs, spread_deg):
        if blocked_sectors:
            i = sector_for(heading, len(blocked_sectors), fov_deg)
            if i is not None and blocked_sectors[i]:
                continue
        cost = abs(heading - target_bearing_deg)
        if best is None or cost < best[0]:
            best = (cost, heading)
    if best is None:
        return None
    heading = best[1]
    return Command(heading, speed_for(heading, max_speed, spread_deg, nearest_cm, stop_cm, slow_cm))
