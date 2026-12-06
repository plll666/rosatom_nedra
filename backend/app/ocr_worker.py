"""Распознавание номера и отметки устья по соседним подписям."""

import re
import sys
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from .anchors import Label, detect_anchors, horizontal_runs, water_depth_fits
from .auto_contours import detect_auto_traces
from .evaluation.annotation import Anchor
from .layers import RockTemplates, horizontal_grid_rows, suggest_layers
from .models import Borehole, Layer, TableData
from .ore import extract_ore
from .worker_events import WellPublisher


class WellMatch(NamedTuple):
    well: Borehole
    number: Label
    elevation: Label
    water: Label | None


def report_progress(stage: str) -> None:
    if filename := os.environ.get('SECTION_OCR_PROGRESS'):
        Path(filename).write_text(stage, encoding='ascii')


def read_labels(image: np.ndarray, ocr: RapidOCR) -> list[Label]:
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


def retry_depth_labels(image: np.ndarray, ocr: RapidOCR, mouth: Anchor, unit: int) -> tuple[list[Label], str]:
    x, y = round(mouth.x), round(mouth.y)
    left, right = max(0, x - 2 * unit), x + 2 * unit + 1
    top, bottom = y + 4 * unit, y + 79 * unit
    crop = image[top:bottom, left:right]
    if crop.shape[0] < unit or not crop.shape[1]:
        return [], 'depth_crop'

    def candidates(reads: list[Label]) -> list[Label]:
        return [replace(label, left=label.left + left, right=label.right + left,
                        top=label.top + top, bottom=label.bottom + top)
                for label in reads if not label.blue and re.fullmatch(r'\d{1,3}\.\d{1,2}', label.text)]

    recovered = candidates(read_labels(crop, ocr))
    if recovered:
        return recovered, 'depth_crop'
    contrast = cv2.createCLAHE(clipLimit=2).apply(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))
    return candidates(read_labels(cv2.cvtColor(contrast, cv2.COLOR_GRAY2RGB), ocr)), 'depth_contrast'


def water_arrow(mask: np.ndarray, label: Label, unit: int, axis_x: float) -> int | None:
    """Find the downward cyan triangle attached to a nearby depth label."""
    candidates = []
    for left, right, y in horizontal_runs(mask, label.bottom, label.bottom + round(1.8 * unit),
                                         label.right, .85 * unit):
        width = right - left + 1
        center = (left + right) / 2
        if not .48 * unit <= width <= unit or not .65 * unit <= abs(center - axis_x) <= 1.8 * unit:
            continue
        taper = y + round(.33 * unit)
        tip = None
        for row in range(taper, taper + round(.45 * unit)):
            widths = [r - l + 1 for l, r, _ in horizontal_runs(mask, row, row + 1, center, unit)
                      if abs((l + r) / 2 - center) <= .2 * unit]
            if len(widths) != 1 or not 2 <= widths[0] <= width * .72:
                break
            if widths[0] <= width * .42:
                tip = row + 1
        if tip is not None and tip - taper >= round(.15 * unit):
            candidates.append(tip)
    if candidates and max(candidates) - min(candidates) <= 2:
        return max(candidates)
    return None


def retry_water_label(image: np.ndarray, ocr: RapidOCR, mouth: Anchor, bottom: Anchor,
                      unit: int, original: Label | None) -> tuple[Label, Anchor, str] | None:
    x, y = round(mouth.x), round(mouth.y)
    left, top = max(0, x - 5 * unit), max(0, y - round(1.25 * unit))
    crop = image[top:y + 4 * unit, left:x + 2 * unit].astype(np.int16)
    red, green, blue = crop.transpose(2, 0, 1)
    delta = blue - red
    mask = (delta > 18) & (green - red > 12)
    if mask.sum() < unit * unit / 4:
        return None

    def locate(label: Label) -> Anchor | None:
        tip = water_arrow(mask, label, unit, mouth.x - left)
        if tip is None or not water_depth_fits(mouth, bottom, tip + top, float(label.text)):
            return None
        slope = (bottom.x - mouth.x) / (bottom.y - mouth.y)
        return Anchor(x=mouth.x + (tip + top - mouth.y) * slope, y=tip + top, text=label.text)

    if original is not None:
        position = locate(replace(original, left=original.left - left, right=original.right - left,
                                  top=original.top - top, bottom=original.bottom - top))
        if position is not None:
            return original, position, 'full_page'

    clean = np.where(mask, 255 - delta.clip(0, 120) * 255 // 120, 255).astype(np.uint8)
    for source, crop_image in (('water_crop', clean), ('water_binary', np.where(mask, 0, 255).astype(np.uint8))):
        enlarged = cv2.resize(crop_image, None, fx=2, fy=2)
        candidates = []
        for read in read_labels(cv2.cvtColor(enlarged, cv2.COLOR_GRAY2RGB), ocr):
            if not re.fullmatch(r'\d{1,3}(?:\.\d{1,2})?', read.text):
                continue
            label = replace(read, left=read.left // 2, right=(read.right + 1) // 2,
                            top=read.top // 2, bottom=(read.bottom + 1) // 2, blue=True)
            anchor = locate(label)
            if anchor is not None:
                candidates.append((replace(label, left=label.left + left, right=label.right + left,
                                           top=label.top + top, bottom=label.bottom + top), anchor, source))
        if candidates:
            return candidates[0] if len(candidates) == 1 else None
    return None


def find_wells(labels: list[Label]) -> list[WellMatch]:
    elevations = [label for label in labels if re.fullmatch(r"-?\d{1,4}\.\d{1,2}", label.text) and not label.blue]
    depths = [label for label in labels if re.fullmatch(r"\d{1,3}(?:\.\d{1,2})?", label.text) and label.blue]
    pairs = []
    for label in labels:
        if not re.fullmatch(r"\d{3,6}", label.text) or label.blue:
            continue
        for index, elevation in enumerate(elevations):
            vertical = (elevation.top - label.top) / label.height
            horizontal = abs(elevation.x - label.x) / label.height
            if 0 < vertical < 2.8 and horizontal < 1.6:
                pairs.append((vertical + horizontal, -min(label.confidence, elevation.confidence), label, index))

    wells = {}
    used_elevations = set()
    for _, _, label, index in sorted(pairs, key=lambda pair: pair[:2]):
        if label.text in wells or index in used_elevations:
            continue
        used_elevations.add(index)
        elevation = elevations[index]
        mouth = float(elevation.text)
        water_labels = [depth for depth in depths if abs(depth.x - label.x) <= 4 * label.height
                        and 0 <= depth.top - elevation.top <= 35 * label.height]
        depth = min(water_labels, key=lambda item: abs(item.x - label.x), default=None)
        wells[label.text] = WellMatch(Borehole(number=label.text, mouth_elevation=mouth),
                                      label, elevation, depth)
    return sorted(wells.values(), key=lambda match: match.elevation.x)


def label_evidence(label: Label) -> dict:
    return dict(asdict(label), center=[label.x, (label.top + label.bottom) / 2],
                bbox=[label.left, label.top, label.right, label.bottom])


if __name__ == "__main__":
    with Image.open(sys.argv[1]) as drawing:
        width, height = drawing.size
        image = np.asarray(drawing.convert("RGB"))
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, max_side_len=5200)
    full_page_source = 'full_page'
    labels = read_labels(image, ocr)
    matches = find_wells(labels)
    if not matches:
        contrast = cv2.createCLAHE(clipLimit=2).apply(cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 0])
        backup = read_labels(cv2.cvtColor(contrast, cv2.COLOR_GRAY2RGB), ocr)
        matches = find_wells(backup)
        if matches:
            labels = backup
            full_page_source = 'full_page_contrast'
    data = TableData(boreholes=[match.well for match in matches])
    if '--evidence' in sys.argv[2:]:
        report_progress('anchors')
        evidence = [{**label_evidence(label), 'source': full_page_source} for label in labels]
        well_labels = {match.well.number: {'number': {**label_evidence(match.number), 'source': full_page_source},
                                          'mouth_elevation': {**label_evidence(match.elevation), 'source': full_page_source},
                                          'water_depth': None}
                       for match in matches}
        try:
            anchor_matches = [(match.well, match.elevation, match.water) for match in matches]

            def retry(mouth: Anchor, unit: int) -> list[Label]:
                recovered, source = retry_depth_labels(image, ocr, mouth, unit)
                evidence.extend({**label_evidence(label), 'source': source} for label in recovered)
                return recovered

            geometry = detect_anchors(image, anchor_matches, labels, retry)
        except ValueError as error:
            print(f'Anchor detection failed: {error}', file=sys.stderr)
            geometry = []
        by_number = {well.number: well for well in geometry}
        for match in matches:
            well = by_number.get(match.well.number)
            if well is None:
                continue
            if well.water is not None:
                label, label_source = match.water, full_page_source
            else:
                recovered = retry_water_label(image, ocr, well.mouth, well.bottom, match.elevation.height, match.water)
                if recovered is None:
                    continue
                label, well.water, label_source = recovered
            match.well.water_elevation = round(match.well.mouth_elevation - float(label.text), 2)
            source = {**label_evidence(label), 'source': label_source}
            well_labels[well.number]['water_depth'] = source
            if label_source != full_page_source:
                evidence.append(source)
        anchors = [well.model_dump() for well in geometry]
        auto_trace_started = perf_counter()
        try:
            auto_traces = [trace.model_dump() for trace in
                           detect_auto_traces(image, geometry, [label['bbox'] for label in evidence])]
        except cv2.error as error:
            print(f'Contour detection failed: {error}', file=sys.stderr)
            auto_traces = None
        auto_trace_seconds = round(perf_counter() - auto_trace_started, 4)
        layer_proposals = {}
        layer_error = False
        publish = WellPublisher()
        published = set()

        def publish_well(match):
            number = match.well.number
            publish({'table': TableData(boreholes=[match.well]).model_dump(),
                     'width': width, 'height': height, 'labels': [],
                     'well_labels': {number: well_labels[number]},
                     'anchors': [anchor for anchor in anchors if anchor['number'] == number],
                     'layer_proposals': {number: layer_proposals.get(number, [])},
                     'layer_error': layer_error, 'ore_proposals': {}})
            published.add(number)

        if geometry and '--layers' in sys.argv[2:]:
            report_progress('layers')
            try:
                templates = RockTemplates()
                axes = [well.mouth.x for well in geometry if well.mouth is not None]
                grid_rows = horizontal_grid_rows(image, min(axes), max(axes))
            except (OSError, ValueError, cv2.error) as error:
                layer_error = True
                print(f'Layer detection failed: {error}', file=sys.stderr)
            else:
                for match in matches:
                    well = by_number.get(match.well.number)
                    if well is None:
                        continue
                    try:
                        proposals = suggest_layers(image, match.well, well, match.elevation.height, templates, grid_rows)
                        if '--no-auto-lithology' in sys.argv[2:]:
                            for item in proposals:
                                item['description'] = ''
                        layers = [Layer(bottom_elevation=item['elevation'], description=item['description'])
                                  for item in proposals]
                    except (ValueError, cv2.error) as error:
                        layer_error = True
                        print(f'Layer detection failed for {well.number}: {error}', file=sys.stderr)
                        continue
                    if proposals:
                        match.well.layers = layers
                        layer_proposals[well.number] = proposals
                    publish_well(match)
        for match in matches:
            if match.well.number not in published:
                publish_well(match)
        ore_proposals, ore_legend = {}, None
        if geometry and '--layers' in sys.argv[2:]:
            report_progress('ore')
            ore_proposals, ore_legend = extract_ore(image, labels, data, geometry,
                                                    {match.well.number: match.elevation.height for match in matches})
        print(json.dumps({'table': data.model_dump(), 'width': width, 'height': height, 'labels': evidence,
                          'well_labels': well_labels, 'anchors': anchors, 'layer_proposals': layer_proposals,
                          'layer_error': layer_error,
                          'auto_traces': auto_traces, 'auto_trace_seconds': auto_trace_seconds,
                          'ore_legend': ore_legend, 'ore_proposals': ore_proposals}))
    else:
        print(data.model_dump_json())
