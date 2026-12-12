import math

import numpy as np

from truck_bringup.scan_matcher import ScanMapper

# 6 x 4 m room with a box in it, the truck starting near the middle
WALLS = [((-3, -2), (3, -2)), ((3, -2), (3, 2)), ((3, 2), (-3, 2)), ((-3, 2), (-3, -2)),
         ((1.5, 0.8), (2.1, 0.8)), ((1.5, 0.8), (1.5, 1.4)), ((1.5, 1.4), (2.1, 1.4)), ((2.1, 0.8), (2.1, 1.4))]


def scan(pose, rng, n=360):
    """Scan points in base_link (lidar at its origin), 1 cm noise."""
    a = pose[2] + np.linspace(-math.pi, math.pi, n, endpoint=False)
    d = np.c_[np.cos(a), np.sin(a)]
    r = np.full(n, 99.0)
    for p, q in WALLS:
        p, e = np.array(p, float), np.array(q, float) - np.array(p, float)
        w = p - pose[:2]
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (w[0] * e[1] - w[1] * e[0]) / den
            s = (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
        hit = (np.abs(den) > 1e-9) & (t > 0) & (s >= 0) & (s <= 1)
        r[hit] = np.minimum(r[hit], t[hit])
    r += rng.normal(0, 0.01, n)
    b = a - pose[2]
    return np.c_[r * np.cos(b), r * np.sin(b)]


def test_tracks_a_drive_and_maps_the_room():
    rng = np.random.RandomState(1)
    m, pose, worst = ScanMapper(size_m=12.0), np.zeros(3), 0.0
    assert m.update(scan(pose, rng))
    for k in range(90):                            # 0.4 m/s at 6 Hz, curving both ways
        w = math.radians(5.0) * math.sin(k / 12.0)
        pose = pose + np.array([0.067 * math.cos(pose[2]), 0.067 * math.sin(pose[2]), w]) * (1 if k < 25 else -0.5)
        assert m.update(scan(pose, rng), dyaw=w * (1 if k < 25 else -0.5) + rng.normal(0, 0.003))
        worst = max(worst, math.hypot(*(m.pose[:2] - pose[:2])))
    assert worst < 0.08
    assert abs(m.pose[2] - pose[2]) < math.radians(2)
    g = m.occupancy()

    def cell(x, y):
        return g[int((y - m.origin) / m.res), int((x - m.origin) / m.res)]
    assert 0 <= cell(0.0, 0.0) < 25                # floor is free
    assert cell(-5.0, -5.0) == -1                  # outside the room is unknown
    col = int((0.0 - m.origin) / m.res)
    row = int((2.0 - m.origin) / m.res)
    assert g[row - 2:row + 3, col].max() >= 65     # the wall is there


def test_a_scan_from_elsewhere_is_rejected_and_leaves_the_map_alone():
    rng = np.random.RandomState(2)
    m = ScanMapper(size_m=12.0)
    m.update(scan(np.zeros(3), rng))
    before = m.logodds.copy()
    junk = rng.uniform(-3, 3, (300, 2))
    assert not m.update(junk) and m.lost == 1
    assert (m.logodds == before).all()


def test_map_continues_next_run_but_not_from_another_place(tmp_path):
    rng = np.random.RandomState(3)
    m, path = ScanMapper(size_m=12.0), str(tmp_path / 'm.npz')
    m.update(scan(np.zeros(3), rng))
    for k in range(1, 11):
        m.update(scan(np.array([0.08 * k, 0.0, 0.0]), rng))
    m.save(path)
    again = ScanMapper(size_m=12.0)
    assert again.load(path)
    here = np.array([0.9, 0.15, math.radians(10)])              # nudged since it was parked
    assert again.resume(scan(here, rng))
    assert np.abs(again.pose - here).max() < 0.05
    other = ScanMapper(size_m=12.0)
    other.load(path)
    assert not other.resume(rng.uniform(-3, 3, (300, 2)))
    assert not ScanMapper(size_m=10.0).load(path)
