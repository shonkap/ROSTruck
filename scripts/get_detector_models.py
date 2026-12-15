#!/usr/bin/env python3
"""Download the pretrained object detection models (YOLOX, Apache 2.0).

    python3 scripts/get_detector_models.py [folder]        default: ./models

The Jetson image does this while building. Python 3.6, no extra packages.

The Jetson's OpenCV 4.5.0 can't load the models as they are: they start by
rearranging the picture's pixels ("Focus": every 2x2 block becomes 4 channel
groups) with a kind of Slice it doesn't know. So that first step is cut out of
the file, and YoloxDetector does it before handing the picture over.
"""
import hashlib
import os
import sys
import urllib.request

URL = 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/'
SHA256 = {
    'yolox_nano.onnx': 'c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d',
    'yolox_tiny.onnx': '427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7',
}
INPUT_SHAPE = (1, 12, 208, 208)        # 416x416x3 after the rearranging

# An .onnx file is a protobuf message: a list of (field number, wire type, value).
# These are the few field numbers needed here (from onnx.proto).
MODEL_GRAPH = 7
GRAPH_NODE, GRAPH_INPUT = 1, 11
NODE_INPUT, NODE_OUTPUT, NODE_TYPE = 1, 2, 4
VARINT, FIXED64, BYTES, FIXED32 = 0, 1, 2, 5


def read_varint(data, pos):
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def write_varint(value):
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def read_message(data):
    fields, pos = [], 0
    while pos < len(data):
        key, pos = read_varint(data, pos)
        wire = key & 7
        if wire == VARINT:
            value, pos = read_varint(data, pos)
        else:
            if wire == BYTES:
                size, pos = read_varint(data, pos)
            else:
                size = {FIXED64: 8, FIXED32: 4}[wire]
            value, pos = data[pos:pos + size], pos + size
        fields.append((key >> 3, wire, value))
    return fields


def write_message(fields):
    out = []
    for number, wire, value in fields:
        out.append(write_varint(number << 3 | wire))
        if wire == VARINT:
            out.append(write_varint(value))
        else:
            if wire == BYTES:
                out.append(write_varint(len(value)))
            out.append(value)
    return b''.join(out)


def picture_input(name):
    """A graph input: float numbers of INPUT_SHAPE."""
    shape = write_message([(1, BYTES, write_message([(1, VARINT, n)])) for n in INPUT_SHAPE])
    tensor = write_message([(1, VARINT, 1), (2, BYTES, shape)])
    return write_message([(1, BYTES, name), (2, BYTES, write_message([(1, BYTES, tensor)]))])


def cut_out_focus(model):
    """Remove the leading Slice nodes and the Concat joining them; what the Concat
    produced becomes the model's input."""
    model = read_message(model)
    at = [i for i, f in enumerate(model) if f[0] == MODEL_GRAPH][0]
    graph = read_message(model[at][2])
    kept, join_output = [], None
    for number, wire, value in graph:
        if number == GRAPH_NODE and join_output is None:
            node = read_message(value)
            kind = [v for n, _, v in node if n == NODE_TYPE][0]
            if kind == b'Slice':
                continue
            if kind == b'Concat':
                join_output = [v for n, _, v in node if n == NODE_OUTPUT][0]
                continue
        kept.append((number, wire, value))
    if join_output is None:
        raise ValueError('no Focus step found: is this a YOLOX model?')
    kept = [(n, w, picture_input(join_output)) if n == GRAPH_INPUT else (n, w, v) for n, w, v in kept]
    model[at] = (MODEL_GRAPH, BYTES, write_message(kept))
    return write_message(model)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'models'
    if not os.path.isdir(folder):
        os.makedirs(folder)
    for name, checksum in sorted(SHA256.items()):
        data = urllib.request.urlopen(URL + name, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != checksum:
            sys.exit('{}: wrong checksum, not used'.format(name))
        with open(os.path.join(folder, name), 'wb') as f:
            f.write(cut_out_focus(data))
        print('{}: ok'.format(name))


if __name__ == '__main__':
    main()
