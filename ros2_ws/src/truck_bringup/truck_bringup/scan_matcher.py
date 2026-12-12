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
        self._fields = None

    # ------------------------------------------------------------ geometry

    def _cells(self, pts, pose):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x = pose[0] + c * pts[:, 0] - s * pts[:, 1]
        y = pose[1] + s * pts[:, 0] + c * pts[:, 1]
        return np.c_[(x - self.origin) / self.res - 0.5, (y - self.origin) / self.res - 0.5]

    def _field(self, sigma):
        """Likelihood of a scan point per cell: 1 on a wall, fading over sigma m."""
        if self._fields is None:
            occ = self.logodds > 0.5
            d = cv2.distanceTransform(np.where(occ, 0, 255).astype(np.uint8), cv2.DIST_L2, 5) * self.res
            self._fields = d
        return np.exp(-0.5 * (self._fields / sigma) ** 2).astype(np.float32)

    def _search(self, pts, centre, span, step, span_a, step_a, sigma):
        """Best pose on a regular grid around centre. Returns (pose, score)."""
        off = np.arange(-span, span + 1e-9, step)
        ox, oy = [o.ravel() for o in np.meshgrid(off, off)]
        # a slight pull towards the prediction: decides ties along bare corridors
        pull = 0.02 * (ox ** 2 + oy ** 2) / max(span, 1e-6) ** 2
        field = self._field(sigma)
        best, best_s, best_raw = None, -1.0, 0.0
        for da in np.arange(-span_a, span_a + 1e-9, step_a):
            c = self._cells(pts, (centre[0], centre[1], centre[2] + da))
            u = (c[:, 0:1] + ox[None, :] / self.res).astype(np.float32)
            v = (c[:, 1:2] + oy[None, :] / self.res).astype(np.float32)
            raw = cv2.remap(field, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).mean(0)
            s = raw - pull
            k = int(np.argmax(s))
            if s[k] > best_s:
                best_s, best_raw = s[k], float(raw[k])
                best = np.array([centre[0] + ox[k], centre[1] + oy[k], centre[2] + da])
        return best, best_raw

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
        ends = np.round(self._cells(pts, self.pose)).astype(np.int32)
        start = tuple(int(v) for v in np.round(self._cells(np.array([sensor], float), self.pose))[0])
        free = np.zeros((self.n, self.n), np.uint8)
        for e in ends:
            cv2.line(free, start, (int(e[0]), int(e[1])), 1)
        inside = ((ends >= 0) & (ends < self.n)).all(1)
        hit = np.zeros_like(free)
        hit[ends[inside, 1], ends[inside, 0]] = 1
        hit, free = hit > 0, free > 0
        free &= ~hit
        self.logodds[hit] += HIT
        self.logodds[free] += MISS
        np.clip(self.logodds, L_MIN, L_MAX, out=self.logodds)
        self.seen |= hit | free
        self._fields = None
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
        self._fields = None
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
