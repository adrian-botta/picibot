import local_planner as lp


def test_heads_at_target_when_clear():
    cmd = lp.choose(target_bearing_deg=14, blocked_sectors=[])
    assert cmd.target_heading_deg == 15  # nearest of -45, -30, ..., 45
    assert 0 < cmd.target_speed < 1


def test_avoids_blocked_sector():
    blocked = [False, False, False, True, False, False, False]  # straight ahead blocked
    cmd = lp.choose(target_bearing_deg=0, blocked_sectors=blocked)
    assert cmd.target_heading_deg != 0
    assert lp.sector_for(cmd.target_heading_deg, 7, 102) != 3


def test_all_blocked_returns_none():
    assert lp.choose(0, [True] * 7) is None


def test_speed_drops_near_obstacles_and_in_turns():
    assert lp.speed_for(0, 1.0, 45, nearest_cm=10) == 0
    assert lp.speed_for(0, 1.0, 45, nearest_cm=100) == 1.0
    assert lp.speed_for(0, 1.0, 45, nearest_cm=37.5) == 0.5
    assert lp.speed_for(45, 1.0, 45) == 0.5


def test_candidate_arcs():
    assert lp.candidate_arcs(5, 40) == [-40, -20, 0, 20, 40]
    assert lp.candidate_arcs(1) == [0.0]
