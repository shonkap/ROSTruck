#!/usr/bin/env python3
"""How fast and how good is the object detector on this machine? Python 3.6.

    python3 scripts/detector_bench.py --models /opt/models picture.jpg ...
    python3 scripts/detector_bench.py --models /opt/models --truck http://localhost:8080

Runs both models on the GPU (if there is one) and the CPU, prints what they see
and the time per picture. --out saves the pictures with the boxes drawn in.
"""
import argparse
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'truck_bringup'))
from truck_bringup.detection import YoloxDetector  # noqa: E402


def load_pictures(args):
    pictures = [(os.path.basename(p), cv2.imread(p)) for p in args.pictures]
    if args.truck:
        jpg = urllib.request.urlopen(args.truck.rstrip('/') + '/api/camera.jpg', timeout=5).read()
        pictures.append(('truck.jpg', cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)))
    return [(n, p) for n, p in pictures if p is not None]


def measure(detector, picture, rounds):
    detector.detect(picture)                      # the first run includes loading
    t0 = time.time()
    for _ in range(rounds):
        found = detector.detect(picture)
    return found, 1000.0 * (time.time() - t0) / rounds


def save_with_boxes(path, picture, found):
    picture = picture.copy()
    for d in found:
        x0, y0, x1, y1 = d.bbox
        cv2.rectangle(picture, (x0, y0), (x1, y1), (60, 255, 60), 2)
        cv2.putText(picture, '{} {:.2f}'.format(d.label, d.confidence), (x0 + 3, y0 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 255, 60), 1)
    cv2.imwrite(path, picture)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pictures', nargs='*')
    ap.add_argument('--truck', help="also take the truck's current camera picture from this address")
    ap.add_argument('--models', default=os.path.join(REPO, 'models'))
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--out')
    args = ap.parse_args()
    pictures = load_pictures(args)
    if not pictures:
        ap.error('no readable picture given')
    print('OpenCV', cv2.__version__)
    for model in ('yolox_nano', 'yolox_tiny'):
        for allow_gpu in (True, False):
            detector = YoloxDetector(os.path.join(args.models, model + '.onnx'), allow_gpu=allow_gpu)
            if allow_gpu and detector.runs_on == 'CPU':
                continue
            for name, picture in pictures:
                found, ms = measure(detector, picture, args.rounds)
                print('{} {} {}: {:.0f} ms  {}'.format(model, detector.runs_on, name, ms, ', '.join(
                    '{} {:.2f}'.format(d.label, d.confidence) for d in found) or '-'))
                if args.out:
                    save_with_boxes(os.path.join(args.out, model + '_' + name), picture, found)


if __name__ == '__main__':
    main()
