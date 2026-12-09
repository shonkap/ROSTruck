import pytest

from fc_bridge.safety import FORWARD, REVERSE, SpeedCaps, limit_forward


def test_most_restrictive_fresh_cap_wins_and_curvature_kept():
    s = SpeedCaps(max_age=1.0)
    s.update('stereo', FORWARD, 0.4, 0.0)
    s.update('lidar', FORWARD, 0.2, 0.0)
    lin, ang, by = s.apply(0.5, 0.5, 0.5)
    assert (lin, by) == (0.2, 'lidar') and ang == pytest.approx(0.2)   # curvature 1.0 kept


def test_reverse_cap_only_from_lidar():
    s = SpeedCaps()
    s.update('stereo', FORWARD, 0.0, 0.0)          # wall ahead
    assert s.apply(-0.2, 0.3, 0.1) == (-0.2, 0.3, None)   # reversing away is fine
    s.update('lidar_rear', REVERSE, 0.0, 0.0)      # ...unless something is behind too
    lin, ang, by = s.apply(-0.2, 0.3, 0.1)
    assert lin == 0.0 and by == 'lidar_rear'


def test_stale_guard_is_ignored_and_reported():
    s = SpeedCaps(max_age=1.0)
    s.update('stereo', FORWARD, 0.0, 0.0)
    assert s.apply(0.3, 0.0, 0.5)[0] == 0.0
    assert s.apply(0.3, 0.0, 2.0)[0] == 0.3
    assert s.stale_sources(2.0) == ['stereo']


def test_one_guard_caps_both_directions_independently():
    s = SpeedCaps(max_age=1.0)
    s.update('lidar guard', FORWARD, 0.0, 0.0)      # wall ahead
    s.update('lidar guard', REVERSE, 0.3, 0.0)      # room behind
    assert s.apply(0.5, 0.0, 0.1)[0] == 0.0
    assert s.apply(-0.5, 0.0, 0.1)[0] == -0.3
    assert s.stale_sources(5.0) == ['lidar guard']


def test_forward_limit_caps_forward_only_and_keeps_curvature():
    lin, ang, limited = limit_forward(2.0, 0.4, 1.0)
    assert limited and lin == pytest.approx(1.0) and ang == pytest.approx(0.2)
    # reverse and slow forward pass through untouched
    assert limit_forward(-2.0, 0.4, 1.0) == (-2.0, 0.4, False)
    assert limit_forward(0.5, 0.4, 1.0) == (0.5, 0.4, False)
    # 0 disables the limit
    assert limit_forward(3.0, 0.4, 0.0) == (3.0, 0.4, False)
