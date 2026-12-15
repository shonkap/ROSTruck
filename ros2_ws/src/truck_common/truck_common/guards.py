"""Collision guards: shared maths and topics. Python 3.6.

Every guard (stereo, lidar, map) publishes std_msgs/Float32 on

    safety/<source>/forward_limit   m/s cap while driving forward (99 = none)
    safety/<source>/reverse_limit   m/s cap while reversing      (99 = none)
    safety/<source>/front_distance  m ahead of the front bumper  (99 = clear)
    safety/<source>/rear_distance   m behind the rear bumper     (99 = clear)

and the lidar and stereo guards also publish what they see right now as
safety/<source>/points (PointCloud2, base_link) for LiveObstacles.

fc_bridge applies the strictest fresh limit to every cmd_vel; the navigator
and the web page use the nearest fresh distance (Obstacles).
"""
import math
import time

import numpy as np
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32

from truck_common.clouds import cloud_to_xy, solid_objects, thin

NO_LIMIT = 99.0
MAX_POSE_WAIT = 1.0     # s, obstacle points wait this long for the truck's pose
CLEAR = 50.0            # any distance >= this means "nothing seen"
SOURCES = ('stereo', 'lidar', 'map')
LIMITS = ('forward_limit', 'reverse_limit')
DISTANCES = ('front_distance', 'rear_distance')


def topic(source, name):
    return 'safety/{}/{}'.format(source, name)


def ramp(distance, stop, slow, max_speed):
    """Speed cap: 0 inside `stop`, linear up to max_speed at `slow`, none beyond."""
    if distance is None or distance >= slow:
        return NO_LIMIT
    if distance <= stop:
        return 0.0
    return max_speed * (distance - stop) / (slow - stop)


def corridor_distances(points, front_x, rear_x, half_width, min_points=2):
    """Nearest obstacle ahead of the front bumper (x > front_x) and behind the
    rear bumper (x < rear_x) within |y| <= half_width, for Nx2 points in the
    truck frame. Points inside the footprint (the truck itself, its mast,
    localization error) are ignored; min_points rejects single noisy hits.
    Returns (front, rear), each None when clear."""
    if len(points) == 0:
        return None, None
    x, y = points[:, 0], points[:, 1]
    lane = np.abs(y) <= half_width
    ahead = np.sort(x[lane & (x > front_x)] - front_x)
    behind = np.sort(rear_x - x[lane & (x < rear_x)])
    front = float(ahead[min_points - 1]) if len(ahead) >= min_points else None
    rear = float(behind[min_points - 1]) if len(behind) >= min_points else None
    return front, rear


class GuardPublisher(object):
    """Publishes one guard's limits and distances on the standard topics."""

    def __init__(self, node, source, rear=True):
        names = LIMITS + DISTANCES if rear else (LIMITS[0], DISTANCES[0])
        self._pubs = {n: node.create_publisher(Float32, topic(source, n), 10) for n in names}

    def publish(self, front, rear, stop, slow, max_speed):
        vals = {'forward_limit': ramp(front, stop, slow, max_speed),
                'reverse_limit': ramp(rear, stop, slow, max_speed),
                'front_distance': NO_LIMIT if front is None else front,
                'rear_distance': NO_LIMIT if rear is None else rear}
        for n, pub in self._pubs.items():
            pub.publish(Float32(data=float(vals[n])))


class Obstacles(object):
    """Nearest obstacle ahead / behind over all guards' fresh distances.
    Thread-safe enough for reading from HTTP threads (plain float reads)."""

    def __init__(self, node, max_age=1.0):
        self._max_age = max_age
        self._d = {}            # (source, name) -> (distance, time)
        for s in SOURCES:
            for n in DISTANCES:
                node.create_subscription(Float32, topic(s, n),
                                         lambda m, k=(s, n): self._d.__setitem__(k, (m.data, time.time())), 10)

    def _nearest(self, name, sources=SOURCES):
        now = time.time()
        vals = [d for (s, n), (d, t) in list(self._d.items())
                if n == name and s in sources and now - t <= self._max_age and d < CLEAR]
        return min(vals) if vals else None

    def front(self, sources=SOURCES):
        return self._nearest('front_distance', sources)

    def rear(self, sources=SOURCES):
        return self._nearest('rear_distance', sources)

    def seen(self):
        """Sources heard from recently."""
        now = time.time()
        return sorted(set(s for (s, _), (_, t) in list(self._d.items()) if now - t <= self._max_age))


def to_world(points, pose):
    """Truck-frame points -> map frame, pose = (x, y, yaw)."""
    if len(points) == 0:
        return points
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * points[:, 0] - s * points[:, 1], pose[1] + s * points[:, 0] + c * points[:, 1]]


class ObstacleMemory(object):
    """Remembers where the cameras saw obstacles after they leave the view. ROS-free.

    Low furniture is under the lidar's plane, so a lidar-only map never shows it:
    without this the truck backs off from it and plans straight back into it.
    Forgotten after keep_s, as it may have been a person. Only what was seen
    min_looks times, at least look_gap s apart, is remembered: counting every
    picture instead would remember more noise the faster the cameras run."""

    def __init__(self, keep_s=45.0, cell=0.05, min_looks=3, look_gap=0.3):
        self._keep, self._cell, self._min, self._gap = keep_s, cell, min_looks, look_gap
        self._cells = {}          # (ix, iy) -> [looks, last time seen, time of the last look]

    def add(self, t, pts):
        for c in set(map(tuple, np.floor(np.asarray(pts) / self._cell).astype(int).tolist())):
            e = self._cells.setdefault(c, [0, t, -math.inf])
            e[1] = t
            if t - e[2] >= self._gap:
                e[0], e[2] = e[0] + 1, t

    def points(self, t):
        self._cells = {c: e for c, e in self._cells.items() if t - e[1] <= self._keep}
        good = [c for c, e in self._cells.items() if e[0] >= self._min]
        return (np.array(good, float) + 0.5) * self._cell if good else np.zeros((0, 2))


class LiveObstacles(object):
    """What the lidar and stereo guards saw in the last `memory` seconds, in
    the map frame - for planning around things that aren't in the SLAM map
    (yet): a cat walks in front, the path goes around it. Kept a few seconds
    so an obstacle isn't forgotten the moment it leaves the cameras' view.
    Things only a few mm in size are dropped as noise (solid_objects); the
    stop guards still react to anything close.

    pose_at(stamp) -> (x, y, yaw) or None while it isn't known yet. Points wait
    for the pose of the moment they were seen: put on the map with the pose
    before that, walls end up 10-20 cm off in turns and block the path."""

    def __init__(self, node, pose_at, memory=3.0, max_range=2.5, min_range=0.3, sources=('lidar', 'stereo')):
        self._low = ObstacleMemory()
        self._pose_at, self._memory, self._range, self._min = pose_at, memory, max_range, min_range
        self._waiting = []        # (arrival time, stamp, source, Nx2 truck-frame points)
        self._seen = []           # (time, Nx2 map points)
        self._cache = (-1e9, np.zeros((0, 2)))
        for s in sources:
            node.create_subscription(PointCloud2, topic(s, 'points'),
                                     lambda m, s=s: self._on_points(m, s), 10)

    def _on_points(self, msg, source='lidar'):
        pts = cloud_to_xy(msg)
        if len(pts):    # not too far (noisy), not on the truck itself (mast, own body)
            r = np.hypot(pts[:, 0], pts[:, 1])
            pts = pts[(r <= self._range) & (r >= self._min)]
        now = time.time()
        self._seen = [(t, p) for t, p in self._seen if now - t <= self._memory]
        self._waiting.append((now, msg.header.stamp, source, pts))
        self._place_waiting(now)

    def _place_waiting(self, now):
        """Put the points on the map whose pose is known by now."""
        still_waiting = []
        for item in self._waiting:
            arrived, stamp, source, pts = item
            pose = self._pose_at(stamp)
            if pose is None:
                if now - arrived <= MAX_POSE_WAIT:      # else: the mapper is lost, drop them
                    still_waiting.append(item)
                continue
            pts = to_world(pts, pose)
            self._seen.append((arrived, pts))
            if source == 'stereo' and len(pts):
                self._low.add(arrived, pts)
        self._waiting = still_waiting

    def points(self, max_age=0.5):
        """Recent obstacle points (map frame). Recomputed at most every max_age s:
        the clustering is plain Python, too slow for every control-loop tick."""
        now = time.time()
        if now - self._cache[0] > max_age:
            self._place_waiting(now)
            fresh = [p for t, p in self._seen if now - t <= self._memory and len(p)]
            # merge repeated hits first (1 cm), then drop few-mm specks
            pts = solid_objects(thin(np.vstack(fresh), cell=0.01)) if fresh else np.zeros((0, 2))
            self._cache = (now, np.vstack([pts, self._low.points(now)]))
        return self._cache[1]
