"""Bridge the current section engine to the web application's table and overlay.

The workbook is an output only. No reference annotations are used as CV input.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from math import ceil, floor
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from section_engine.lithology import load_catalog
from section_engine.profiles import extract_document
from .auto_contours import detect_auto_traces
from .evaluation.annotation import AnnotatedWell
from .models import MAX_LAYERS_PER_WELL, Borehole, Layer, TableData
from .ocr_worker import read_labels, report_progress
from .ore import extract_ore
from .worker_events import WellPublisher

RESOURCE_DIR = Path(__file__).resolve().parents[1] / 'resources'


def project_result(result: dict, width: int, height: int) -> dict:
    """Keep all source fields in evidence; refuse table overflow instead of truncation."""
    rows, anchors, proposals = [], [], {}
    numbers = set()
    for well in result['wells']:
        number = str(well['number']['value'])
        if number in numbers:
            raise ValueError(f'Номер {number} повторяется в разных профилях. Загружайте профили отдельно.')
        numbers.add(number)
        if len(well['layers']) > MAX_LAYERS_PER_WELL:
            raise ValueError(f'Скважина {number}: больше {MAX_LAYERS_PER_WELL} слоёв; данные не обрезаны.')
        value = lambda key: well[key]['value']
        rows.append(Borehole(number=number, mouth_elevation=value('collar_elevation_m'),
            water_elevation=value('water_elevation_m'), layers=[Layer(
                bottom_elevation=layer['bottom_elevation_m']['value'],
                description=layer['lithology_description']['value'] or '') for layer in well['layers']]))
        proposals[number] = [{'elevation': layer['bottom_elevation_m']['value'],
                             'top_elevation': layer['top_elevation_m']['value'],
                             'description': layer['lithology_description']['value'] or '',
                             'lithology_candidates': []} for layer in well['layers']]
        axis = well['axis']
        depth = value('total_depth_m')
        confirmed = all(any(e.get('point') is not None for e in well[field]['evidence'])
                        for field in ('collar_elevation_m', 'total_depth_m'))
        if depth is None or depth <= 0 or axis[-1][1] <= axis[0][1] or not confirmed:
            continue
        point = lambda xy: dict(x=xy[0], y=xy[1])
        # Do not present a calculated water point as an observed marker.
        anchor = dict(number=number, mouth={**point(axis[0]), 'text': str(value('collar_elevation_m'))},
                      bottom={**point(axis[-1]), 'text': str(depth)}, water=None,
                       layers=[], layer_points={}, table_layers={})
        for index, layer in enumerate(well['layers']):
            xy = layer.get('bottom_point_px')
            elevation = layer['bottom_elevation_m']['value']
            if xy is not None:
                boundary = {**point(xy), 'elevation': elevation,
                            'lithology': layer['lithology_description']['value'] or ''}
                anchor['layer_points'][index] = boundary
                anchor['layers'].append(boundary)
        anchors.append(AnnotatedWell.model_validate(anchor).model_dump(mode='json'))
    return dict(table=TableData(boreholes=rows).model_dump(), width=width, height=height,
                labels=[], well_labels={}, anchors=anchors, layer_proposals=proposals,
                layer_error=False, ore_proposals={}, passes=[], engine_result=result)


def run(image_path: Path, *, legend_id: str | None = None, auto_lithology=True,
        extract_layers=True, ore_legend=None, on_well=None) -> dict:
    started = perf_counter()
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert('RGB'))
    report_progress('labels')
    engine = RapidOCR(text_score=.1, use_cls=False, intra_op_num_threads=2, inter_op_num_threads=1, max_side_len=2000)
    catalog = load_catalog(RESOURCE_DIR / 'legends' / legend_id / 'catalog.json') if legend_id and auto_lithology else None
    cascade = None

    def classify(image, well, layer, patches, selected_catalog):
        nonlocal cascade
        report_progress('lithology')
        if cascade is None:
            from section_engine.refined_lithology import RefinedLithology
            cascade = RefinedLithology(os.environ.get('DINO_MODEL_DIR', '/srv/models/dinov2-small'))
        return cascade.classify_layer(image, well, layer, patches, selected_catalog)

    def publish(partial):
        if on_well is not None:
            preview = project_result(partial, rgb.shape[1], rgb.shape[0])
            if not extract_layers:
                for row in preview['table']['boreholes']:
                    row['layers'] = []
                preview['layer_proposals'] = {}
                for anchor in preview['anchors']:
                    anchor['layers'], anchor['layer_points'], anchor['table_layers'] = [], {}, {}
            on_well(preview)

    report_progress('layers')
    result, diagnostics = extract_document(rgb, engine, catalog=catalog,
        legend_id=legend_id if catalog else None, contact_method='profile_dotted', layer_classifier=classify,
        merge_strokes=True, **({'on_well': publish} if on_well is not None else {}))
    failed = [item for item in diagnostics if item.get('reason') == 'extraction_error']
    if failed:
        raise ValueError('Ошибка CV в одном из профилей: ' + str(failed[0].get('error', '')))
    evidence = project_result(result, rgb.shape[1], rgb.shape[0])
    if not extract_layers:
        for row in evidence['table']['boreholes']:
            row['layers'] = []
        evidence['layer_proposals'] = {}
        for anchor in evidence['anchors']:
            anchor['layers'], anchor['layer_points'], anchor['table_layers'] = [], {}, {}
    anchors = [AnnotatedWell.model_validate(item) for item in evidence['anchors']]
    if extract_layers and anchors:
        report_progress('ore')
        labels = read_labels(rgb, engine)
        table = TableData.model_validate(evidence['table'])
        units = {str(well['number']['value']): max(8, round(
            (well['number']['evidence'][0]['bbox'][3] - well['number']['evidence'][0]['bbox'][1])))
                 for well in result['wells']}
        evidence['ore_proposals'], ore_legend = extract_ore(rgb, labels, table, anchors, units, ore_legend)
        evidence['table'] = table.model_dump()
    contour_started = perf_counter()
    try:
        # The engine's OCR boxes and projected anchors already use original raster coordinates.
        label_boxes = []
        for diagnostic in diagnostics:
            for field in ('headers', 'footers', 'water_records'):
                for label in diagnostic.get(field, []):
                    left, top, right, bottom = label['bbox']
                    label_boxes.append((floor(left), floor(top), ceil(right), ceil(bottom)))
        profile_by_number = {str(well['number']['value']): well.get('profile_id') for well in result['wells']}
        anchors_by_profile: dict[str | None, list[AnnotatedWell]] = {}
        for anchor in anchors:
            anchors_by_profile.setdefault(profile_by_number[anchor.number], []).append(anchor)
        traces = {}
        for profile_anchors in anchors_by_profile.values():
            for trace in detect_auto_traces(rgb, profile_anchors, label_boxes):
                traces[trace.id] = trace.model_dump(mode='json')
        auto_traces = list(traces.values())
    except cv2.error as error:
        print(f'Contour detection failed: {error}', file=sys.stderr)
        auto_traces = None
    evidence.update(engine_diagnostics=diagnostics, ore_legend=ore_legend,
                    auto_traces=auto_traces, auto_trace_seconds=round(perf_counter() - contour_started, 4),
                    lithology_legend=legend_id if catalog else None,
                    passes=[dict(source='section_engine/profile_dotted', labels=len(result['wells']),
                                 seconds=round(perf_counter()-started, 3))])
    if cascade:
        evidence['cascade'] = dict(cascade.info, stats=dict(cascade.stats))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--evidence', action='store_true')
    parser.add_argument('--layers', action='store_true')
    parser.add_argument('--no-auto-lithology', action='store_true')
    parser.add_argument('--ore', choices=['annex-10', 'annex-66'])
    parser.add_argument('--lithology-legend', choices=['appendix-10', 'appendix-23', 'appendix-66'])
    args = parser.parse_args()
    publish = WellPublisher()
    with redirect_stdout(sys.stderr):
        evidence = run(args.image, legend_id=args.lithology_legend, auto_lithology=not args.no_auto_lithology,
                       extract_layers=args.layers, ore_legend=args.ore,
                       on_well=publish if publish.folder is not None else None)
    print(json.dumps(evidence))


if __name__ == '__main__':
    main()
