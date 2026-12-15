"""Object detection -> map landmarks. ROS-free parts, Python 3.6.

Detectors return Detection(label, confidence, (x0, y0, x1, y1)) in pixels of
the LEFT rectified image. Swap in your own model by writing a class with a
`detect(bgr_image) -> [Detection]` method (see OnnxDetector for the shape).
"""
import math
from collections import namedtuple

import cv2
import numpy as np

Detection = namedtuple('Detection', 'label confidence bbox')


class ColorBlobDetector(object):
    """Demo detector: large, strongly saturated blobs of one hue range.

    Good for testing the whole pipeline with a coloured object (the sim room
    has a red bin). Not a real object detector - replace with your model."""

    def __init__(self, label='red_object', hue_ranges=((0, 6), (174, 180)), min_sat=190,
                 min_val=90, min_area=600):
        self.label, self.hue_ranges = label, hue_ranges
        self.min_sat, self.min_val, self.min_area = min_sat, min_val, min_area

    def detect(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.hue_ranges:
            mask |= cv2.inRange(hsv, (lo, self.min_sat, self.min_val), (hi, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                continue
            fill = area / float(w * h)
            if fill < 0.4:           # thin streaks / texture scribbles
                continue
            out.append(Detection(self.label, round(min(1.0, fill), 2), (int(x), int(y), int(x + w), int(y + h))))
        return out


# The 80 everyday things of the COCO dataset, in the order the pretrained models use.
COCO_LABELS = (
    'person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,'
    'parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,'
    'tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,'
    'tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,'
    'hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,'
    'keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,'
    'hair drier,toothbrush').split(',')


def use_gpu_if_possible(net):
    """Run an OpenCV network on the Jetson's GPU. Returns 'GPU' or 'CPU'."""
    if cv2.cuda.getCudaEnabledDeviceCount() < 1:
        return 'CPU'
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
    return 'GPU'


class YoloxDetector(object):
    """Pretrained YOLOX (Apache 2.0), knows COCO_LABELS. Download: scripts/get_detector_models.py"""

    INPUT = 416                 # px, what yolox_nano and yolox_tiny were exported for

    def __init__(self, model_path, conf=0.4, nms=0.45, allow_gpu=True):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.runs_on = use_gpu_if_possible(self.net) if allow_gpu else 'CPU'
        self.names, self.conf, self.nms = COCO_LABELS, conf, nms
        self._cells, self._strides = self._output_grid()

    def _output_grid(self):
        """The model gives one row per grid cell, for cells of 8, then 16, then 32 px."""
        cells, strides = [], []
        for stride in (8, 16, 32):
            n = self.INPUT // stride
            ys, xs = np.mgrid[0:n, 0:n]
            cells.append(np.c_[xs.ravel(), ys.ravel()])
            strides.append(np.full((n * n, 1), stride))
        return np.vstack(cells).astype(np.float32), np.vstack(strides).astype(np.float32)

    def detect(self, bgr):
        scale = min(self.INPUT / float(bgr.shape[0]), self.INPUT / float(bgr.shape[1]))
        self.net.setInput(self._fit_to_input(bgr, scale))
        return self.parse(self.net.forward()[0], scale, bgr.shape)

    def _fit_to_input(self, bgr, scale):
        """Keeps the shape of things: scaled down, the rest filled with grey."""
        small = cv2.resize(bgr, (int(bgr.shape[1] * scale), int(bgr.shape[0] * scale)))
        padded = np.full((self.INPUT, self.INPUT, 3), 114, np.uint8)
        padded[:small.shape[0], :small.shape[1]] = small
        picture = padded.transpose(2, 0, 1)         # plain 0-255 BGR, as it was trained
        # The model's first step, cut out of the file because the Jetson's OpenCV can't do
        # it: the 4 pixels of every 2x2 block become 4 groups of channels.
        blocks = [picture[:, row::2, col::2] for row, col in ((0, 0), (1, 0), (0, 1), (1, 1))]
        return np.concatenate(blocks)[None].astype(np.float32)

    def parse(self, rows, scale, shape):
        """rows: [x, y, log w, log h, is-something, score per label] per grid cell."""
        scores = rows[:, 5:] * rows[:, 4:5]
        ids = scores.argmax(1)
        best = scores[np.arange(len(rows)), ids]
        keep = best >= self.conf
        if not keep.any():
            return []
        rows, ids, best = rows[keep], ids[keep], best[keep]
        centre = (rows[:, :2] + self._cells[keep]) * self._strides[keep] / scale
        size = np.exp(rows[:, 2:4]) * self._strides[keep] / scale
        corner = centre - size / 2
        out = []
        for k in np.unique(ids):                    # overlapping boxes of the same label -> the best one
            of_label = np.nonzero(ids == k)[0]
            boxes = np.c_[corner[of_label], size[of_label]].astype(float).tolist()
            picked = cv2.dnn.NMSBoxes(boxes, best[of_label].astype(float).tolist(), self.conf, self.nms)
            for i in of_label[np.array(picked).flatten().astype(int)]:
                x0, y0 = np.maximum(corner[i], 0)
                x1, y1 = np.minimum(corner[i] + size[i], (shape[1], shape[0]))
                out.append(Detection(self.names[k], round(float(best[i]), 2), (int(x0), int(y0), int(x1), int(y1))))
        return sorted(out, key=lambda d: -d.confidence)


class OnnxDetector(object):
    """YOLO-style ONNX model through OpenCV DNN (CUDA on the Jetson if built in).

    Expects output rows [cx, cy, w, h, score_class_0, score_class_1, ...]
    (YOLOv5/v8 export, 640x640 input). Adjust parse() for other heads."""

    def __init__(self, model_path, class_names, input_size=640, conf=0.4, nms=0.45, use_cuda=True):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        if use_cuda:
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
            except Exception:
                pass
        self.names, self.size, self.conf, self.nms = list(class_names), input_size, conf, nms

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(bgr, 1 / 255.0, (self.size, self.size), swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()
        return self.parse(out, w, h)

    def parse(self, out, w, h):
        rows = out[0]
        if rows.shape[0] < rows.shape[1]:        # YOLOv8: (84, N) -> (N, 84)
            rows = rows.T
        boxes, scores, ids = [], [], []
        sx, sy = w / float(self.size), h / float(self.size)
        for r in rows:
            cls = r[4:] if rows.shape[1] == 4 + len(self.names) else r[5:] * r[4]
            k = int(np.argmax(cls))
            s = float(cls[k])
            if s < self.conf:
                continue
            cx, cy, bw, bh = r[:4]
            boxes.append([int((cx - bw / 2) * sx), int((cy - bh / 2) * sy), int(bw * sx), int(bh * sy)])
            scores.append(s)
            ids.append(k)
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.nms)
        keep = np.array(keep).flatten() if len(keep) else []
        return [Detection(self.names[ids[i]] if ids[i] < len(self.names) else str(ids[i]),
                          round(scores[i], 2),
                          (boxes[i][0], boxes[i][1], boxes[i][0] + boxes[i][2], boxes[i][1] + boxes[i][3]))
                for i in keep]


def quat_rotate(q, p):
    """Rotate point p by quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    px, py, pz = p
    # t = 2 * cross(q.xyz, p); p' = p + w * t + cross(q.xyz, t)
    tx, ty, tz = 2 * (y * pz - z * py), 2 * (z * px - x * pz), 2 * (x * py - y * px)
    return (px + w * tx + (y * tz - z * ty),
            py + w * ty + (z * tx - x * tz),
            pz + w * tz + (x * ty - y * tx))


class LandmarkMap(object):
    """Merges repeated sightings into stable landmarks (running average).

    A landmark is only confirmed when it was seen often enough AND the
    sightings agree (spread <= max_spread): a real object lands in the same
    place from every viewpoint, a false detection (e.g. a red shape painted on
    a wall, ranged as if it stood on the floor) jumps around."""

    def __init__(self, merge_radius=0.6, min_sightings=3, max_spread=0.3):
        self.items = []          # dicts: label, x, y, n, confidence, last, recent
        self.merge_radius, self.min_sightings = merge_radius, min_sightings
        self.max_spread = max_spread

    @staticmethod
    def spread(lm):
        pts = lm['recent']
        if len(pts) < 2:
            return 0.0
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        return math.sqrt(sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in pts) / len(pts))

    def add(self, label, x, y, confidence, t):
        for lm in self.items:
            if lm['label'] == label and math.hypot(lm['x'] - x, lm['y'] - y) < self.merge_radius:
                n = min(lm['n'], 20)
                lm['x'] = (lm['x'] * n + x) / (n + 1)
                lm['y'] = (lm['y'] * n + y) / (n + 1)
                lm['n'] += 1
                lm['confidence'] = max(lm['confidence'], confidence)
                lm['last'] = t
                lm['recent'] = (lm['recent'] + [(x, y)])[-20:]
                return lm
        lm = {'label': label, 'x': x, 'y': y, 'n': 1, 'confidence': confidence, 'last': t,
              'recent': [(x, y)]}
        self.items.append(lm)
        return lm

    def candidates(self):
        """Every tracked landmark, confirmed or not (for tuning / debugging)."""
        return [{'label': lm['label'], 'x': round(lm['x'], 2), 'y': round(lm['y'], 2),
                 'sightings': lm['n'], 'spread_m': round(self.spread(lm), 2)}
                for lm in sorted(self.items, key=lambda l: -l['n'])]

    def confirmed(self):
        """Landmarks seen often enough to trust, labelled uniquely (couch, couch_2, ...)."""
        out, counts = [], {}
        for lm in sorted(self.items, key=lambda l: -l['n']):
            if lm['n'] < self.min_sightings or self.spread(lm) > self.max_spread:
                continue
            k = counts.get(lm['label'], 0) + 1
            counts[lm['label']] = k
            name = lm['label'] if k == 1 else '{}_{}'.format(lm['label'], k)
            out.append({'label': name, 'x': round(lm['x'], 2), 'y': round(lm['y'], 2),
                        'sightings': lm['n'], 'confidence': lm['confidence'],
                        'spread_m': round(self.spread(lm), 2)})
        return out


def rule_matches(rule, det_label, distance):
    """rule: {"label": "person", "max_distance": 1.0, "task": {...}}"""
    if rule.get('label') not in (det_label, '*'):
        return False
    md = rule.get('max_distance')
    return md is None or (distance is not None and distance <= md)
