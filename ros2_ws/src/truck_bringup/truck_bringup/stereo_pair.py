"""All the stereo processing, for the guard, detector and stereo_check. Python 3.6.

  input        StereoPair, intrinsics
  disparity    Disparity (fast, on the truck), disparity_sgbm (slow, stereo_check)
  depth -> 3D  obstacle_points (guard), bbox_point / ground_point (detector)
  calibration  rectify_maps, row_error_features, row_error_board (stereo_check)

The nodes only decide what to do with the results.

StereoPair subscribes to a left/right image pair and their camera_info,
waits for frames with identical stamps (the camera node and the sim relay
stamp both images of a pair the same) and hands them on at most rate_hz.
"""
import math
import time
from collections import namedtuple

import cv2
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from truck_bringup.camera_info_yaml import baseline_m
from truck_common.images import gray

Intrinsics = namedtuple('Intrinsics', 'fx fy cx cy baseline')


def intrinsics(left_info, right_info, scale=1.0):
    """Rectified intrinsics of the left camera (scaled) + the baseline (m)."""
    p = left_info.p
    return Intrinsics(p[0] * scale, p[5] * scale, p[2] * scale, p[6] * scale, baseline_m(right_info.p))


class StereoPair(object):
    """callback(left_img, right_img, left_info, right_info) per matched pair."""

    def __init__(self, node, left_topic, right_topic, callback, rate_hz=None):
        self._cb, self._rate = callback, rate_hz
        self._info = {'left': None, 'right': None}
        self._img = {'left': None, 'right': None}
        self._last = 0.0
        for side, topic in (('left', left_topic), ('right', right_topic)):
            node.create_subscription(CameraInfo, topic.rsplit('/', 1)[0] + '/camera_info',
                                     lambda m, s=side: self._info.__setitem__(s, m), qos_profile_sensor_data)
            node.create_subscription(Image, topic, lambda m, s=side: self._on_img(s, m),
                                     qos_profile_sensor_data)

    def _on_img(self, side, msg):
        self._img[side] = msg
        l, r = self._img['left'], self._img['right']
        if l is None or r is None or None in self._info.values():
            return
        if (l.header.stamp.sec, l.header.stamp.nanosec) != (r.header.stamp.sec, r.header.stamp.nanosec):
            return
        now = time.time()
        if self._rate and now - self._last < 1.0 / self._rate:
            return
        self._last = now
        self._img = {'left': None, 'right': None}
        self._cb(l, r, self._info['left'], self._info['right'])


class Disparity(object):
    """Block matching tuned for the Nano's CPU (run it downscaled)."""

    def __init__(self, num_disparities=64, block_size=11):
        self._bm = cv2.StereoBM_create(numDisparities=num_disparities, blockSize=block_size)
        self._bm.setUniquenessRatio(12)
        self._bm.setTextureThreshold(10)

    def __call__(self, left_bgr, right_bgr, scale=1.0):
        """Disparity (float32; <= 0 = no match) in pixels of the images downscaled by `scale`."""
        left, right = gray(left_bgr, scale), gray(right_bgr, scale)
        return self._bm.compute(left, right).astype(np.float32) / 16.0


def disparity_sgbm(left_gray, right_gray):
    """Denser but much slower matcher, for the offline calibration check."""
    sgbm = cv2.StereoSGBM_create(0, 128, 7, uniquenessRatio=10, speckleWindowSize=50,
                                 speckleRange=2)
    return sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0


def obstacle_points(disp, fx, fy, cx, cy, baseline, cam_height, pitch, cam_x=0.0,
                    min_height=0.05, max_height=0.37, max_range=1.5, step=2):
    """Obstacle points (Nx2, truck frame: x forward from base_link, y left) from
    a disparity map, selected by HEIGHT above the floor.

    Every valid disparity pixel becomes a 3D point; with the camera's height
    and downward pitch it gets a height above the floor. Points between
    min_height (5 cm = 2 in) and max_height (the truck's own height + margin)
    up to max_range ahead are obstacles - the floor drops out, low things are
    kept, and a table top the truck fits under is ignored.
    """
    d = disp[::step, ::step]
    vs, us = np.nonzero(d > 1.0)
    if len(vs) == 0 or fx <= 0 or baseline <= 0:
        return np.zeros((0, 2))
    z = fx * baseline / d[vs, us]                  # optical depth
    x = (us * step - cx) * z / fx                  # right
    y = (vs * step - cy) * z / fy                  # down
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd = z * cp - y * sp                          # level-frame forward
    h = cam_height - (y * cp + z * sp)             # height above the floor
    keep = (h >= min_height) & (h <= max_height) & (fwd > 0) & (fwd <= max_range)
    return np.c_[cam_x + fwd[keep], -x[keep]]


def bbox_point(bbox, disp, fx, fy, cx, cy, baseline, scale=1.0):
    """3D point (optical frame: x right, y down, z forward) of a detection,
    from the median valid disparity inside its (shrunk) box. None if no depth.
    disp may be computed on an image downscaled by `scale`."""
    x0, y0, x1, y1 = bbox
    mx, my = (x1 - x0) // 4, (y1 - y0) // 4
    sx0, sy0 = int((x0 + mx) * scale), int((y0 + my) * scale)
    sx1, sy1 = int((x1 - mx) * scale) + 1, int((y1 - my) * scale) + 1
    patch = disp[max(0, sy0):sy1, max(0, sx0):sx1]
    valid = patch[patch > 0.5]
    if valid.size < 5:
        return None
    d = float(np.median(valid)) / scale          # back to full-resolution pixels
    z = fx * baseline / d
    u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)


def ground_point(bbox, fx, fy, cx, cy, cam_height, pitch):
    """3D point (optical frame) where the bottom-centre of the box meets the
    floor, for a camera cam_height above a flat floor, tilted down by pitch.
    Works on texture-less objects stereo can't range. None if the ray doesn't
    hit the floor (bottom of the box at/above the horizon)."""
    x0, y0, x1, y1 = bbox
    u, v = (x0 + x1) / 2.0, float(y1)
    rx, ry, rz = (u - cx) / fx, (v - cy) / fy, 1.0
    # optical (y down, z forward) -> level frame rotated by the pitch:
    y_level = ry * math.cos(pitch) + rz * math.sin(pitch)
    if y_level <= 0.02:
        return None
    t = cam_height / y_level
    return (rx * t, ry * t, rz * t)


def rectify_maps(info):
    K = np.array(info.k, dtype=np.float64).reshape(3, 3)
    D = np.array(info.d, dtype=np.float64)
    R = np.array(info.r, dtype=np.float64).reshape(3, 3)
    P = np.array(info.p, dtype=np.float64).reshape(3, 4)
    if not R.any():
        R = np.eye(3)
    return cv2.initUndistortRectifyMap(K, D, R, P[:, :3], (info.width, info.height), cv2.CV_32FC1)


def row_error_features(left_gray, right_gray):
    """Median/mean |dy| of ORB matches that look like true stereo matches."""
    orb = cv2.ORB_create(1500)
    kl, dl = orb.detectAndCompute(left_gray, None)
    kr, dr = orb.detectAndCompute(right_gray, None)
    if dl is None or dr is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dl, dr)
    dys = []
    for m in matches:
        (xl, yl), (xr, yr) = kl[m.queryIdx].pt, kr[m.trainIdx].pt
        # true stereo matches: right point is left of the left point, and close in row
        if 0.5 < xl - xr < 200 and abs(yl - yr) < 8 and m.distance < 40:
            dys.append(abs(yl - yr))
    if len(dys) < 20:
        return None
    return float(np.mean(dys)), float(np.median(dys)), len(dys)


def row_error_board(left_gray, right_gray, board):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    okl, cl = cv2.findChessboardCorners(left_gray, board, flags=flags)
    okr, cr = cv2.findChessboardCorners(right_gray, board, flags=flags)
    if not (okl and okr):
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cl = cv2.cornerSubPix(left_gray, cl, (5, 5), (-1, -1), crit).reshape(-1, 2)
    cr = cv2.cornerSubPix(right_gray, cr, (5, 5), (-1, -1), crit).reshape(-1, 2)
    return cl, cr
