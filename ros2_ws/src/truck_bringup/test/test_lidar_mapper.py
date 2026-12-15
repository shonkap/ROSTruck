"""The mapper's turn guess between scans (needs ROS messages, no running graph)."""
import math
from collections import deque

import pytest

pytest.importorskip('rclpy')
from sensor_msgs.msg import Imu  # noqa: E402

from truck_bringup.lidar_mapper import LidarMapper  # noqa: E402


class Fake(object):
    _on_imu, _turned = LidarMapper._on_imu, LidarMapper._turned

    def __init__(self):
        self._yaws, self._last_yaw = deque(maxlen=40), None

    def imu(self, t, rate, heading=0.0):
        m = Imu()
        m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
        m.angular_velocity.z = rate
        m.orientation.z, m.orientation.w = math.sin(heading / 2), math.cos(heading / 2)
        self._on_imu(m)


def test_heading_jump_of_the_fc_is_not_a_turn():
    f = Fake()
    for i in range(40):
        f.imu(10 + 0.05 * i, 0.0, heading=1.57 if i < 20 else 0.0)
        if i % 4 == 0:
            assert f._turned(10 + 0.05 * i) == 0.0


def test_real_turn_is_measured():
    f = Fake()
    for i in range(21):
        f.imu(10 + 0.05 * i, 0.5)
    f._turned(10.5)
    assert f._turned(11.0) == pytest.approx(0.25, abs=0.01)


def test_imu_gap_is_not_guessed_over():
    f = Fake()
    f.imu(10.0, 1.0)
    f._turned(10.0)
    f.imu(13.0, 1.0)
    assert f._turned(13.0) == 0.0
