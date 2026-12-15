"""Stereo collision guard: anything 2 in (5 cm) or taller ahead. Python 3.6.

    ros2 run truck_bringup collision_guard              # sim (raw = rectified)
    ros2 run truck_bringup collision_guard --ros-args -p left_topic:=stereo/left/image_rect_color \\
        -p right_topic:=stereo/right/image_rect          # real cameras

Block matching on a downscaled stereo pair (cheap enough for the Nano's CPU)
gives a 3D point per pixel; with the camera's height and pitch each point
gets a height above the floor. Points 5 cm to 0.6 m tall in the truck's lane
are obstacles - the floor drops out, and low things below the lidar's scan
plane are caught. Publishes safety/stereo/forward_limit and front_distance
(from the front bumper, see truck_common/guards.py). It only looks forward;
reversing is covered by the lidar and map guards.
"""
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2

from truck_bringup.stereo_pair import Disparity, StereoPair, intrinsics, obstacle_points
from truck_common.clouds import thin, xy_to_cloud
from truck_common.guards import GuardPublisher, corridor_distances
from truck_common.images import image_to_bgr
from truck_common.ros import run_node


class CollisionGuard(Node):
    def __init__(self):
        super().__init__('collision_guard')
        p = self.declare_parameter
        p('left_topic', 'stereo/left/image_raw')
        p('right_topic', 'stereo/right/image_raw')
        p('stop_distance', 0.30)        # m from the front bumper
        p('slow_distance', 1.10)
        p('max_speed', 1.0)             # m/s at slow_distance (ramp top)
        p('cam_x', 0.16)                # m, cameras ahead of base_link
        p('front_x', 0.25)              # m, front bumper ahead of base_link
        p('rate_hz', 8.0)
        p('scale', 0.5)                 # downscale before matching (CPU)
        p('half_width', 0.20)           # m, corridor half width (truck + margin)
        p('cam_height', 0.25)           # m above the floor
        p('cam_pitch', 0.10)            # rad, down
        p('max_range', 1.5)             # m (stereo depth error grows fast beyond this)
        p('min_height', 0.05)           # m: 2 in - lower than this is "floor"
        p('max_height', 0.37)           # m: the truck's height + margin - it fits under anything higher
        p('min_points', 40)             # obstacle pixels needed (noise rejection)
        g = self._g = lambda n: self.get_parameter(n).value  # noqa: E731
        self._out = GuardPublisher(self, 'stereo', rear=False)
        self._points = self.create_publisher(PointCloud2, 'safety/stereo/points', 10)
        self._disparity = Disparity()
        self._logged = False
        StereoPair(self, g('left_topic'), g('right_topic'), self._update_speed_limit, g('rate_hz'))

    def _update_speed_limit(self, lmsg, rmsg, linfo, rinfo):
        g = self._g
        s = g('scale')
        disp = self._disparity(image_to_bgr(lmsg), image_to_bgr(rmsg), scale=s)
        k = intrinsics(linfo, rinfo, s)
        if not self._logged:
            self._logged = True
            self.get_logger().info(
                'guard: obstacles {:.2f}-{:.2f} m tall within {:.2f} m of the centre line, '
                'up to {:.1f} m ahead ({}x{}, fx {:.0f}, baseline {:.3f} m)'.format(
                    g('min_height'), g('max_height'), g('half_width'), g('max_range'),
                    disp.shape[1], disp.shape[0], k.fx, k.baseline))
        pts = obstacle_points(disp, k.fx, k.fy, k.cx, k.cy, k.baseline,
                              g('cam_height'), g('cam_pitch'), g('cam_x'), g('min_height'),
                              g('max_height'), g('max_range'))
        dist, _ = corridor_distances(pts, g('front_x'), -1e9, g('half_width'), g('min_points'))
        self._points.publish(xy_to_cloud(thin(pts, cell=0.01, min_hits=2), 'base_link', lmsg.header.stamp))
        self._out.publish(dist, None, g('stop_distance'), g('slow_distance'), g('max_speed'))


def main(args=None):
    return run_node(CollisionGuard, args)
