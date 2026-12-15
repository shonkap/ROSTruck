"""Live 2D map from the lidar alone, for the web page. Python 3.6.

    truck.launch.py lidar:=true lidar_map:=true      (ignored with slam:=true)

Publishes map (OccupancyGrid) and TF map -> base_link. Needs no cameras and no
calibration; the FC's gyro helps in turns. The map is saved to `file` while
driving and continued at the next start if the truck is within ~0.5 m of where it
stopped or of the map's origin; otherwise the old file is archived next to it
and a new map starts, with the truck at its origin. Drive slowly, above all in turns: one scan takes
0.16 s and no loop closure repairs a bad match. See scan_matcher.py.
"""
import array
import math
import os
import time
from collections import deque

import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan

from truck_bringup.scan_guard import scan_to_points
from truck_bringup.scan_matcher import ScanMapper
from truck_common.ros import LATCHED, Tf, run_node


class LidarMapper(Node):
    def __init__(self):
        super().__init__('lidar_mapper')
        p = self.declare_parameter
        p('size_m', 24.0)
        p('resolution', 0.05)
        p('max_range', 8.0)
        p('map_period_s', 1.0)
        p('save_period_s', 20.0)
        p('file', '')                   # '' = don't keep the map
        self._max_range = self.get_parameter('max_range').value
        self._mapper = ScanMapper(self.get_parameter('size_m').value, self.get_parameter('resolution').value)
        self._tf = Tf(self)
        self._mount = None
        self._br = tf2_ros.TransformBroadcaster(self)
        self._yaws = deque(maxlen=40)            # (time, gyro turn so far)
        self._last_yaw = None
        self._published = -1
        self._saved = 0
        self._resume_left = 0
        self._was_lost = False
        self._pub = self.create_publisher(OccupancyGrid, 'map', LATCHED)
        self.create_subscription(Imu, 'fc/imu', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.create_timer(self.get_parameter('map_period_s').value, self._publish_map)
        self._file = os.path.expanduser(self.get_parameter('file').value)
        if self._file and os.path.exists(self._file):
            try:
                if self._mapper.load(self._file):
                    self._resume_left = 12       # scans (~2 s) to recognise the place
                    self._saved = self._mapper.updates
            except Exception as exc:
                self.get_logger().error('cannot read {}: {}'.format(self._file, exc))
            if not self._resume_left:
                self._new_map()
        else:
            self.get_logger().info('new map, the truck is at its origin')
        self.create_timer(self.get_parameter('save_period_s').value, self.save)

    def _new_map(self):
        old = '{}_{}.npz'.format(os.path.splitext(self._file)[0], time.strftime('%Y-%m-%d_%H%M%S'))
        os.rename(self._file, old)
        self._mapper = ScanMapper(self.get_parameter('size_m').value, self.get_parameter('resolution').value)
        self._resume_left = self._saved = 0
        self.get_logger().warn('place not recognised in the saved map: kept it as {}, starting a new one'.format(old))

    def save(self):
        m = self._mapper
        if not self._file or self._resume_left or m.updates == self._saved:
            return
        try:
            d = os.path.dirname(self._file)
            if d and not os.path.isdir(d):
                os.makedirs(d)
            m.save(self._file)
            self._saved = m.updates
        except (IOError, OSError) as exc:
            self.get_logger().error('cannot save the map: {}'.format(exc))

    def _on_imu(self, msg):
        # The turn RATE, summed up. Not the FC's heading: that one jumps when its
        # EKF re-aligns, e.g. by 90 deg the moment it starts to use our own pose.
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t0, yaw = self._yaws[-1] if self._yaws else (t, 0.0)
        if not 0.0 <= t - t0 < 0.5:
            self._yaws.clear()
            self._last_yaw = None
            yaw = 0.0
        else:
            yaw += msg.angular_velocity.z * (t - t0)
        self._yaws.append((t, yaw))

    def _turned(self, t):
        """Gyro turn since the previous scan (0 without IMU data near t)."""
        if not self._yaws:
            return 0.0
        ts, yaw = min(self._yaws, key=lambda q: abs(q[0] - t))
        if abs(ts - t) > 0.3:
            self._last_yaw = None
            return 0.0
        last, self._last_yaw = self._last_yaw, yaw
        return 0.0 if last is None else yaw - last

    def _on_scan(self, msg):
        if self._mount is None:
            self._mount = self._tf.pose2d('base_link', msg.header.frame_id)
            if self._mount is None:
                return
        pts = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                             min(msg.range_max, self._max_range), self._mount)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 + 0.5 * msg.scan_time
        pts = pts[::max(1, len(pts) // 540)]
        if self._resume_left:
            if self._mapper.resume(pts):
                self._resume_left = 0
                self.get_logger().info('continuing the saved map (match {:.2f})'.format(self._mapper.score))
            else:
                self._resume_left -= 1
                if not self._resume_left:
                    self._new_map()
                return
        ok = self._mapper.update(pts, self._mount[:2], self._turned(t))
        lost = self._mapper.lost >= 5
        if lost != self._was_lost:
            self._was_lost = lost
            if lost:
                self.get_logger().warn('lost: scans stopped matching the map (too fast?). '
                                       'Stop, or go back to where it last matched.')
            else:
                self.get_logger().info('found the truck in the map again')
        if not ok:
            return                               # pose goes stale rather than wrong
        x, y, yaw = [float(v) for v in self._mapper.pose]
        tf = TransformStamped()
        tf.header.stamp = Time(nanoseconds=int(t * 1e9)).to_msg()     # mid-scan
        tf.header.frame_id, tf.child_frame_id = 'map', 'base_link'
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self._br.sendTransform(tf)

    def _publish_map(self):
        m = self._mapper
        if self._resume_left or m.updates == self._published:
            return
        self._published = m.updates
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = m.res
        msg.info.width = msg.info.height = m.n
        msg.info.origin.position.x = msg.info.origin.position.y = m.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', m.occupancy().tobytes())
        self._pub.publish(msg)


def main(args=None):
    return run_node(LidarMapper, args, on_exit=lambda n: n.save())


if __name__ == '__main__':
    main()
