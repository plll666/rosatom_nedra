"""Распознавание номера и отметки устья по соседним подписям."""

import re
import sys
import json
from dataclasses import asdict

import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from .anchors import Label, detect_anchors
from .models import Borehole, TableData


def read_labels(image: np.ndarray) -> list[Label]:
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, max_side_len=5200)
    labels = []
    result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_cls=False)
    for polygon, text, confidence in result or []:
        if confidence < 0.78:
            continue
        corners = np.asarray(polygon)
        bounds = (image.shape[1], image.shape[0])
        left, top = np.floor(corners.min(axis=0)).astype(int).clip(0, bounds)
        right, bottom = np.ceil(corners.max(axis=0)).astype(int).clip(0, bounds)
        if right <= left or bottom <= top:
            continue
        patch = image[top:bottom, left:right].astype(np.int16)
        red, green, blue = patch.transpose(2, 0, 1)
        is_blue = np.count_nonzero((blue - red > 30) & (green - red > 20)) > max(1, red.size * 0.025)
        labels.append(Label(text.strip().replace(',', '.'), int(left), int(top), int(right), int(bottom),
                            bool(is_blue), float(confidence)))
    return sorted(labels, key=lambda label: label.top)


def find_wells(labels: list[Label]) -> list[tuple[Borehole, Label, Label | None]]:
    elevations = [label for label in labels if re.fullmatch(r"\d{3,4}\.\d{1,2}", label.text) and not label.blue]
    depths = [label for label in labels if re.fullmatch(r"\d{1,3}(?:\.\d{1,2})?", label.text) and label.blue]
    wells = {}
    for label in labels:
        if not re.fullmatch(r"\d{3,6}", label.text) or label.blue or label.text in wells:
            continue
        matches = [other for other in elevations if 0 < other.top - label.top < 2.8 * label.height
                   and abs(other.x - label.x) < 1.6 * label.height]
        if not matches:
            continue
        elevation = min(matches, key=lambda other: other.top - label.top + abs(other.x - label.x))
        mouth = float(elevation.text)
        water_labels = [depth for depth in depths if abs(depth.x - label.x) <= 4 * label.height
                        and 0 <= depth.top - elevation.top <= 35 * label.height]
        depth = min(water_labels, key=lambda item: abs(item.x - label.x), default=None)
        water = round(mouth - float(depth.text), 2) if depth else None
        wells[label.text] = (Borehole(number=label.text, mouth_elevation=mouth, water_elevation=water), elevation, depth)
    return sorted(wells.values(), key=lambda match: match[1].x)


if __name__ == "__main__":
    with Image.open(sys.argv[1]) as drawing:
        width, height = drawing.size
        image = np.asarray(drawing.convert("RGB"))
    labels = read_labels(image)
    matches = find_wells(labels)
    data = TableData(boreholes=[well for well, _, _ in matches])
    if '--evidence' in sys.argv[2:]:
        evidence = [dict(asdict(label), center=[label.x, (label.top + label.bottom) / 2],
                         bbox=[label.left, label.top, label.right, label.bottom]) for label in labels]
        try:
            anchors = [well.model_dump() for well in detect_anchors(image, matches, labels)]
        except ValueError as error:
            print(f'Anchor detection failed: {error}', file=sys.stderr)
            anchors = []
        print(json.dumps({'table': data.model_dump(), 'width': width, 'height': height, 'labels': evidence, 'anchors': anchors}))
    else:
        print(data.model_dump_json())
