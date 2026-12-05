"""Проверка подписей номеров, устьев, забоев и воды по ручной транскрипции PDF."""

import argparse
import sys
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..evaluation.geometry import TOLERANCE_M, VerticalHorizons
from ..evaluation.metrics import edit_counts, well_pairs
from ..main import render_pdf
from ..models import Borehole
from ..pipeline import run_with_evidence


def check_water_marks(truth: dict, evidence: dict) -> dict:
    """Compare graphical marks by well number and vertical pixel coordinate."""
    raster = truth['water_raster']
    if any(raster[key] != evidence[key] for key in ('width', 'height')):
        raise ValueError('Отметки воды относятся к другой версии растра')
    tolerance_px = 3
    reference = {row['number']: row['water_y'] for row in truth['wells']}
    if any(y is not None and not 0 <= y < raster['height'] for y in reference.values()):
        raise ValueError('Эталонная отметка воды вне растра')
    proposed = {well['number']: well['water']['y'] for well in evidence['anchors'] if well.get('water')}
    wells = []
    for number in dict.fromkeys([*reference, *proposed]):
        expected, actual = reference.get(number), proposed.get(number)
        offset = actual - expected if expected is not None and actual is not None else None
        wells.append({'number': number, 'reference_y': expected, 'proposal_y': actual, 'offset_y_px': offset,
                      'matched': offset is not None and abs(offset) <= tolerance_px})
    matched = sum(row['matched'] for row in wells)
    positives = sum(y is not None for y in reference.values())
    return {**raster, 'tolerance_y_px': tolerance_px, 'reference_wells': len(reference),
            'reference_points': positives, 'proposed_points': len(proposed), 'matched': matched,
            'false_positives': len(proposed) - matched, 'false_negatives': positives - matched,
            'precision': matched / len(proposed) if proposed else None,
            'recall': matched / positives if positives else None, 'wells': wells}


def check_vertical_anchors(truth: dict, evidence: dict) -> dict:
    """Check endpoint rows and water depths using a separate manual reading of the marks."""
    anchors = {well['number']: well for well in evidence['anchors']}
    tolerance_px = 3
    rows = []
    for reference in truth['wells']:
        number = reference['number']
        mouth_y, bottom_y = reference['mouth_y'], reference['bottom_y']
        water_y = reference['water_y']
        if not 0 <= mouth_y < bottom_y < evidence['height'] or (
                water_y is not None and not mouth_y <= water_y <= bottom_y):
            raise ValueError(f'Некорректные эталонные отметки скважины {number}')
        anchor = anchors.get(number, {})
        auto_mouth, auto_bottom, auto_water = (anchor.get(key) for key in ('mouth', 'bottom', 'water'))
        mouth_offset = auto_mouth['y'] - mouth_y if auto_mouth else None
        bottom_offset = auto_bottom['y'] - bottom_y if auto_bottom else None
        row = {'number': number, 'reference_mouth_y': mouth_y, 'reference_bottom_y': bottom_y,
               'mouth_offset_y_px': mouth_offset, 'bottom_offset_y_px': bottom_offset,
               'endpoints_within_tolerance': all(offset is not None and abs(offset) <= tolerance_px
                                                 for offset in (mouth_offset, bottom_offset))}
        if water_y is not None:
            label = float(reference['water_depth'])
            manual_depth = (water_y - mouth_y) * float(reference['bottom_depth']) / (bottom_y - mouth_y)
            auto_depth = None
            if auto_mouth and auto_bottom and auto_water and auto_bottom['y'] > auto_mouth['y']:
                span = auto_bottom['y'] - auto_mouth['y']
                auto_depth = (auto_water['y'] - auto_mouth['y']) * float(auto_bottom['text']) / span
            row.update(water_label_depth_m=label, manual_water_depth_m=manual_depth, auto_water_depth_m=auto_depth,
                       manual_depth_minus_label_m=manual_depth - label,
                       auto_depth_minus_label_m=auto_depth - label if auto_depth is not None else None)
        rows.append(row)
    water_rows = [row for row in rows if 'water_label_depth_m' in row]
    summary = {'reference_wells': len(water_rows), 'tolerance_m': TOLERANCE_M}
    for source in ('manual', 'auto'):
        residuals = [row[f'{source}_depth_minus_label_m'] for row in water_rows
                     if row[f'{source}_depth_minus_label_m'] is not None]
        summary[source] = {'checked': len(residuals), 'within_tolerance': sum(abs(r) <= TOLERANCE_M for r in residuals),
                           'rms_m': sqrt(sum(r ** 2 for r in residuals) / len(residuals)) if residuals else None}
    return {'tolerance_y_px': tolerance_px, 'reference_wells': len(rows),
            'pairs_within_tolerance': sum(row['endpoints_within_tolerance'] for row in rows),
            'water_depth_consistency': summary, 'wells': rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--reference', type=Path, default=Path(__file__).resolve().parents[1] / 'sample' / 'annex-18-headings.json')
    args = parser.parse_args()
    truth = json.loads(args.reference.read_text(encoding='utf-8'))
    started = perf_counter()
    with TemporaryDirectory() as directory:
        source = Path(directory) / 'page.png'
        render_pdf(args.pdf, source, truth['page'])
        table, _, evidence = run_with_evidence(source, extract_layers=False)

    reference = [Borehole.model_validate(row) for row in truth['wells']]
    transcription = {row['number']: row for row in truth['wells']}
    anchors = {well['number']: well for well in evidence.get('anchors', []) if well.get('bottom')}
    horizons = VerticalHorizons.model_validate(truth['vertical_horizons']) if 'vertical_horizons' in truth else None
    if horizons and (horizons.width, horizons.height) != (evidence['width'], evidence['height']):
        raise ValueError('Горизонты относятся к другой версии растра')
    horizon_checks = []
    depth_wells = depth_matches = depth_chars = depth_errors = 0
    rows = []
    total = errors = 0
    # Для незапаренных строк считаем пропуски и вставки, а не угадываем порядок разных профилей.
    for expected, found in well_pairs(reference, table.boreholes):
        labels = evidence['well_labels'][found.number] if found else None
        expected_number = expected.number if expected else ''
        expected_mouth = transcription[expected_number]['mouth_elevation'] if expected else ''
        actual_number = labels['number']['text'] if labels else ''
        actual_mouth = labels['mouth_elevation']['text'] if labels else ''
        total += len(expected_number) + len(expected_mouth)
        errors += sum(edit_counts(expected_number, actual_number)) + sum(edit_counts(expected_mouth, actual_mouth))
        row = {'expected_number': expected_number, 'actual_number': actual_number,
               'expected_mouth': expected_mouth, 'actual_mouth': actual_mouth}
        expected_water = transcription.get(expected_number, {}).get('water_depth')
        if expected_water is not None:
            water_label = labels['water_depth'] if labels else None
            anchor = anchors.get(actual_number, {}).get('water')
            row.update(expected_water_depth=expected_water, actual_water_depth=water_label['text'] if water_label else '',
                       water_source=water_label.get('source', 'full_page') if water_label else None, water_point=anchor)
        expected_depth = transcription.get(expected_number, {}).get('bottom_depth')
        if expected_depth is not None:
            anchor = anchors.get(found.number) if found else None
            actual_depth = (anchor['bottom']['text'] or '') if anchor else ''
            depth_wells += 1
            depth_matches += actual_depth == expected_depth
            depth_chars += len(expected_depth)
            depth_errors += sum(edit_counts(expected_depth, actual_depth))
            row.update(expected_bottom_depth=expected_depth, actual_bottom_depth=actual_depth)
            if horizons:
                check = {'number': expected_number, 'mouth_offset_m': None, 'bottom_offset_m': None,
                         'depth_offset_m': None, 'within_tolerance': None}
                if anchor:
                    mouth = horizons.elevation_at(anchor['mouth']['y'])
                    bottom = horizons.elevation_at(anchor['bottom']['y'])
                    reference_mouth, reference_depth = float(expected_mouth), float(expected_depth)
                    offsets = {'mouth_offset_m': mouth - reference_mouth,
                               'bottom_offset_m': bottom - (reference_mouth - reference_depth),
                               'depth_offset_m': mouth - bottom - reference_depth}
                    check.update(offsets, within_tolerance=all(abs(value) <= TOLERANCE_M for value in offsets.values()))
                horizon_checks.append(check)
        rows.append(row)
    report = {'page': truth['page'], 'reference_rows': len(reference), 'ocr_rows': len(table.boreholes),
              'reference_chars': total, 'edit_errors': errors,
              'score': max(0, 1 - errors / total) if total else None, 'rows': rows}
    report['bottom_depth'] = {'reference_wells': depth_wells, 'exact_matches': depth_matches,
                              'reference_chars': depth_chars, 'edit_errors': depth_errors,
                              'score': max(0, 1 - depth_errors / depth_chars) if depth_chars else None}
    water_rows = [row for row in rows if 'expected_water_depth' in row]
    if water_rows:
        reference_chars = sum(len(row['expected_water_depth']) for row in water_rows)
        edit_errors = sum(sum(edit_counts(row['expected_water_depth'], row['actual_water_depth'])) for row in water_rows)
        report['water_depth'] = {'reference_wells': len(water_rows),
                                 'exact_matches': sum(row['expected_water_depth'] == row['actual_water_depth'] for row in water_rows),
                                 'with_point': sum(row['water_point'] is not None for row in water_rows),
                                 'reference_chars': reference_chars, 'edit_errors': edit_errors,
                                 'score': max(0, 1 - edit_errors / reference_chars)}
    if 'water_raster' in truth:
        report['water_marks'] = check_water_marks(truth, evidence)
        if all('mouth_y' in row and 'bottom_y' in row for row in truth['wells']):
            report['vertical_anchors'] = check_vertical_anchors(truth, evidence)
    if horizons:
        report['horizon_check'] = {**horizons.model_dump(), 'm_per_px': horizons.m_per_px,
                                   'tolerance_m': TOLERANCE_M, 'reference_wells': len(horizon_checks),
                                   'checked_wells': sum(row['within_tolerance'] is not None for row in horizon_checks),
                                   'within_tolerance': sum(row['within_tolerance'] is True for row in horizon_checks),
                                   'wells': horizon_checks}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Elapsed: {perf_counter() - started:.2f} s', file=sys.stderr)


if __name__ == '__main__':
    main()
