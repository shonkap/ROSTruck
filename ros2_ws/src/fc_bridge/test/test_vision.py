import math

import pytest

from fc_bridge.vision import VisionFeed, enu_to_ned_pose


def test_enu_to_ned_axes():
    n, e, d, r, p, y = enu_to_ned_pose(1.0, 2.0, 3.0, 0.1, 0.2, 0.0)
    assert (n, e, d) == (2.0, 1.0, -3.0)
    assert r == 0.1 and p == -0.2
    assert y == pytest.approx(math.pi / 2)        # facing ENU +x (east) = NED yaw 90


def test_facing_north_is_ned_yaw_zero():
    assert enu_to_ned_pose(0, 0, 0, 0, 0, math.pi / 2)[5] == pytest.approx(0.0)


def test_velocity_from_motion_in_ned():
    f = VisionFeed()
    f.update(0.0, 0, 0, 0, 0, 0, 0)
    for i in range(1, 20):
        out = f.update(0.1 * i, 0.05 * i, 0, 0, 0, 0, 0)   # 0.5 m/s east
    assert out['ve'] == pytest.approx(0.5, abs=0.01)
    assert abs(out['vn']) < 1e-6
    assert out['reset_counter'] == 0


def test_jump_bumps_reset_counter():
    f = VisionFeed()
    f.update(0.0, 0, 0, 0, 0, 0, 0)
    f.update(0.1, 0.03, 0, 0, 0, 0, 0)
    out = f.update(0.2, 1.5, 0, 0, 0, 0, 0)               # loop closure jump
    assert out['reset_counter'] == 1 and out['ve'] == 0.0


def test_covariance_diagonal():
    out = VisionFeed().update(0.0, 0, 0, 0, 0, 0, 0, pos_std=0.1, yaw_std=0.2)
    c = out['covariance']
    assert len(c) == 21
    assert c[0] == c[6] == c[11] == pytest.approx(0.01)
    assert c[15] == c[18] == c[20] == pytest.approx(0.04)
    assert c[1] == 0.0


def test_predict_carries_a_slow_lidar_pose_along_a_curve():
    # 5 Hz poses of a truck at 0.4 m/s turning at 0.5 rad/s (ENU, left = CCW)
    def truth(t):
        return 0.8 * math.sin(0.5 * t), 0.8 * (1 - math.cos(0.5 * t)), 0.5 * t
    f = VisionFeed()
    for i in range(21):
        x, y, yaw = truth(0.2 * i)
        out = f.update(0.2 * i, x, y, 0, 0, 0, yaw)
    for age in (0.1, 0.3):
        p = f.predict(out, age)
        x, y, yaw = truth(4.0 + age)
        n, e, _, _, _, yw = enu_to_ned_pose(x, y, 0, 0, 0, yaw)
        assert math.hypot(p['n'] - n, p['e'] - e) < 0.02
        assert abs(p['yaw'] - yw) < 0.02
    assert f.predict(out, 5.0)['yaw'] == pytest.approx(f.predict(out, f.MAX_PREDICT_S)['yaw'])


def test_predict_stands_still_after_a_jump():
    f = VisionFeed()
    f.update(0.0, 0, 0, 0, 0, 0, 0)
    f.update(0.2, 0.1, 0, 0, 0, 0, 0.05)
    out = f.update(0.4, 3.0, 0, 0, 0, 0, 1.5)
    p = f.predict(out, 0.3)
    assert (p['n'], p['e'], p['yaw']) == (out['n'], out['e'], out['yaw'])
