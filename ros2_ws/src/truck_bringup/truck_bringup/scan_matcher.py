"""Small 2D lidar mapper: scan-to-map matching on an occupancy grid. ROS-free, py3.6.

Enough to see a room on the web page while driving with the transmitter. There
is no loop closure, so a long drive drifts; RTAB-Map (slam.launch.py) is the
real SLAM. Poses are (x, y, yaw) of base_link in the map frame.
"""
import math
import os

import cv2
import numpy as np

HIT, MISS = 0.85, -0.40
L_MIN, L_MAX = -2.0, 3.5
WALL_MARGIN = 0.7        # m around the walls; further out a scan point counts as 0


class ScanMapper(object):
    def __init__(self, size_m=24.0, resolution=0.05, min_score=0.45):
        self.res = resolution
        self.n = int(round(size_m / resolution))
        self.origin = -0.5 * self.n * resolution        # map x, y of the grid's corner
        self.logodds = np.zeros((self.n, self.n), np.float32)
        self.seen = np.zeros((self.n, self.n), bool)
        self.min_score = min_score
        self.pose = np.zeros(3)
        self.score = 0.0
        self.lost = 0                # consecutive scans that did not match
        self.updates = 0
        self._map_pose = None        # where the map was last updated
        self._wall_distance = None   # m to the nearest wall; None = the map changed
        self._fields = {}            # sigma -> likelihood, made from _wall_distance
        self._field_start = 0.0, 0.0

    # ------------------------------------------------------------ geometry

    def _cells(self, pts, pose):
        """Nx2 grid cells of scan points seen from pose. With a column of yaws
        in pose[2]: the cells for the first yaw, then the second, ..."""
        c, s = np.cos(pose[2]), np.sin(pose[2])
        x = pose[0] + c * pts[:, 0] - s * pts[:, 1]
        y = pose[1] + s * pts[:, 0] + c * pts[:, 1]
        return np.column_stack([x.ravel(), y.ravel()]) / self.res - self.origin / self.res - 0.5

    def _wall_area(self, occupied):
        """(x0, y0, x1, y1): the cells around all walls, with WALL_MARGIN to spare."""
        cols, rows = np.flatnonzero(occupied.any(0)), np.flatnonzero(occupied.any(1))
        if not len(cols):
            return 0, 0, self.n, self.n
        margin = int(math.ceil(WALL_MARGIN / self.res))
        return (max(0, cols[0] - margin), max(0, rows[0] - margin),
                min(self.n, cols[-1] + margin + 1), min(self.n, rows[-1] + margin + 1))

    def _field(self, sigma):
        """Likelihood of a scan point per cell: 1 on a wall, fading over sigma m.
        Returns (field, x0, y0): only the area around the walls, which starts at
        cell x0, y0. Kept until the map changes."""
        if self._wall_distance is None:
            occupied = self.logodds > 0.5
            x0, y0, x1, y1 = self._wall_area(occupied)
            not_wall = np.where(occupied[y0:y1, x0:x1], 0, 255).astype(np.uint8)
            self._wall_distance = cv2.distanceTransform(not_wall, cv2.DIST_L2, 5) * self.res
            self._field_start = float(x0), float(y0)
            self._fields = {}
        if sigma not in self._fields:
            self._fields[sigma] = cv2.exp(-0.5 / sigma ** 2 * self._wall_distance ** 2)
        return (self._fields[sigma],) + self._field_start

    def _search(self, pts, centre, span, step, span_a, step_a, sigma):
        """Best pose on a regular grid around centre. Returns (pose, score)."""
        off = np.arange(-span, span + 1e-9, step)
        ox, oy = [o.ravel() for o in np.meshgrid(off, off)]
        # a slight pull towards the prediction: decides ties along bare corridors
        pull = 0.02 * (ox ** 2 + oy ** 2) / max(span, 1e-6) ** 2
        turns = np.arange(-span_a, span_a + 1e-9, step_a)
        field, x0, y0 = self._field(sigma)
        # One row per turn and scan point, one column per offset: a single
        # remap() looks up every candidate pose at once.
        cells = self._cells(pts, (centre[0], centre[1], centre[2] + turns[:, None]))
        u = np.add.outer((cells[:, 0] - x0).astype(np.float32), (ox / self.res).astype(np.float32))
        v = np.add.outer((cells[:, 1] - y0).astype(np.float32), (oy / self.res).astype(np.float32))
        found = cv2.remap(field, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        raw = found.reshape(len(turns), len(pts), len(ox)).mean(1)
        t, k = np.unravel_index(int(np.argmax(raw - pull)), raw.shape)
        return np.array([centre[0] + ox[k], centre[1] + oy[k], centre[2] + turns[t]]), float(raw[t, k])

    # -------------------------------------------------------------- update

    def update(self, pts, sensor=(0.0, 0.0), dyaw=0.0):
        """pts: Nx2 scan points in base_link; sensor: the lidar in base_link;
        dyaw: gyro turn since the last scan. Returns True if the scan matched."""
        if len(pts) < 30:
            self.lost += 1
            return False
        guess = self.pose + np.array([0.0, 0.0, dyaw])
        if self.updates == 0:
            self.score = 1.0
            self._integrate(pts, sensor)
            return True
        m = pts[::max(1, len(pts) // 180)]
        wide = min(1 + self.lost // 5, 3)          # lost: look further around
        p, _ = self._search(m, guess, 0.30 * wide, 0.05, math.radians(6.0 * wide), math.radians(1.5), 0.12)
        p, _ = self._search(m, p, 0.05, 0.0125, math.radians(1.5), math.radians(0.375), 0.06)
        p, score = self._search(m, p, 0.01, 0.005, math.radians(0.25), math.radians(0.125), 0.06)
        self.score = score
        if score < self.min_score:
            self.lost += 1
            self.pose = guess                      # keep turning with the gyro
            return False
        self.lost = 0
        p[2] = (p[2] + math.pi) % (2 * math.pi) - math.pi
        self.pose = p
        d = p - self._map_pose
        turned = abs((d[2] + math.pi) % (2 * math.pi) - math.pi)
        if self.updates < 5 or math.hypot(d[0], d[1]) > 0.05 or turned > math.radians(3.0):
            self._integrate(pts, sensor)
        return True

    def _integrate(self, pts, sensor):
        """Draw one scan into the map: free along each beam, a wall at its end."""
        ends = np.round(self._cells(pts, self.pose)).astype(np.int32)
        start = np.round(self._cells(np.array([sensor], float), self.pose)).astype(np.int32)
        # Only the part of the map this scan covers is touched.
        corners = np.clip(np.vstack([ends, start]), 0, self.n - 1)
        (x0, y0), (x1, y1) = corners.min(0), corners.max(0) + 1
        area = slice(y0, y1), slice(x0, x1)
        ends, start = ends - (x0, y0), start - (x0, y0)

        beams = np.stack([np.broadcast_to(start, ends.shape), ends], axis=1).astype(np.int32)
        free = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(free, list(beams), False, 1)
        inside = ((ends >= 0) & (ends < (x1 - x0, y1 - y0))).all(1)
        hit = np.zeros(free.shape, bool)
        hit[ends[inside, 1], ends[inside, 0]] = True
        free = (free > 0) & ~hit

        logodds = self.logodds[area]             # a view: changes go into the map
        logodds[hit] += HIT
        logodds[free] += MISS
        np.clip(logodds, L_MIN, L_MAX, out=logodds)
        self.seen[area] |= hit | free
        self._wall_distance = None
        self._map_pose = self.pose.copy()
        self.updates += 1

    # ------------------------------------------------------- run to run

    def save(self, path):
        with open(path + '.tmp', 'wb') as f:
            np.savez_compressed(f, logodds=self.logodds, seen=self.seen, pose=self.pose, res=self.res)
            f.flush()
            os.fsync(f.fileno())
        os.rename(path + '.tmp', path)           # a power cut never leaves half a map

    def load(self, path):
        """Take over a saved map. False if it doesn't fit this grid."""
        with np.load(path) as d:
            if d['logodds'].shape != (self.n, self.n) or abs(float(d['res']) - self.res) > 1e-9:
                return False
            self.logodds, self.seen = d['logodds'].astype(np.float32), d['seen'].astype(bool)
            self.pose = d['pose'].astype(float)
        self._wall_distance = None
        self._map_pose = self.pose.copy()
        self.updates = 5
        return True

    def resume(self, pts, min_score=0.65):
        """Find the truck in a loaded map near where it stopped, or near the
        map's origin. Stricter than tracking: a wrong match would ruin the map."""
        m = pts[::max(1, len(pts) // 180)]
        best, best_s = None, 0.0
        for guess in (self.pose, np.zeros(3)):
            p, _ = self._search(m, guess, 0.60, 0.05, math.radians(24), math.radians(2.0), 0.12)
            p, s = self._search(m, p, 0.05, 0.0125, math.radians(2.0), math.radians(0.5), 0.06)
            if s > best_s:
                best, best_s = p, s
        self.score = best_s
        if best_s < min_score:
            return False
        self.pose, self._map_pose, self.lost = best, best.copy(), 0
        return True

    def occupancy(self):
        """int8 grid as in nav_msgs/OccupancyGrid: -1 unknown, 0..100."""
        p = 100.0 * (1.0 - 1.0 / (1.0 + np.exp(self.logodds)))
        return np.where(self.seen, p, -1).astype(np.int8)
