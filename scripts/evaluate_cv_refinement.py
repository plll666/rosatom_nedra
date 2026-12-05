"""Evaluate saved CV results only; reference data never enter inference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook
from .compare_organizer_example import compare, ordered_match, interval_distance


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def read_reference(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    rows, excluded = [], []
    for row in workbook['Sheet1'].iter_rows(min_row=2, max_col=43):
        if row[0].value is None:
            continue
        number, collar = str(row[0].value), float(row[1].value)
        upper, invalid_tail, layers = collar, False, []
        for column in range(3, 39, 2):
            bottom, description = row[column], row[column+1]
            if bottom.value is None and description.value is None:
                continue
            if bottom.value is None or description.value is None:
                raise ValueError('Incomplete reference pair '+bottom.coordinate)
            z = float(bottom.value)
            entry = dict(top_elevation_m=upper, bottom_elevation_m=z, description=str(description.value),
                         bottom_cell=bottom.coordinate, description_cell=description.coordinate)
            invalid_tail = invalid_tail or z >= upper
            if invalid_tail:
                excluded.append(dict(number=number, **entry))
            else:
                layers.append(entry)
            upper = z
        rows.append(dict(number=number, row=row[0].row, collar_elevation_m=collar,
                         water_elevation_m=row[2].value, layers=layers, ore=[]))
    workbook.close()
    return rows, excluded


def norm(text):
    return ' '.join(text.lower().replace('ё', 'е').split())


def organizer_metrics(result, references, mapping):
    report = compare(references, result, [1., 5.])
    for tolerance in report['totals']['tolerances']:
        t = tolerance['tolerance_m']
        errors = [m['absolute_error_m'] for w in report['wells']
                  for metric in w['metrics'] if metric['tolerance_m'] == t for m in metric['boundary_matches']]
        tolerance['mse_matched_only_m2'] = mean(e*e for e in errors) if errors else None
        class_correct = assigned = compared = mapped_count = 0
        for ref in references:
            well = next((w for w in result['wells'] if str(w['number']['value']) == ref['number']), None)
            mapped_count += sum(norm(layer['description']) in mapping for layer in ref['layers'])
            if well is None:
                continue
            layers = [dict(top_elevation_m=l['top_elevation_m']['value'], bottom_elevation_m=l['bottom_elevation_m']['value']) for l in well['layers']]
            for i, j, _ in ordered_match(ref['layers'], layers, interval_distance, t):
                expected = mapping.get(norm(ref['layers'][i]['description']))
                actual = well['layers'][j]['lithology_code']['value']
                if expected is not None:
                    compared += 1; assigned += actual is not None; class_correct += actual == expected
        tolerance.update(mapped_reference_intervals=mapped_count, whole_interval_and_mapped_class_correct=class_correct,
                         geometry_matched_mapped_intervals=compared, assigned_on_matched_mapped_intervals=assigned)
    return report['totals']


def dataset_metrics(result, labels):
    reports = []
    for tolerance in [5, 10]:
        rows = []
        for ref in labels['wells']:
            well = next((w for w in result['wells'] if str(w['number']['value']) == ref['number']), None)
            pred = []
            if well:
                for layer in well['layers'][:-1]:
                    y = layer['bottom_point_px'][1]
                    ignored = labels.get('excluded_service_lines', [])+ref.get('annotation_only', [])
                    if not any(item['y'][0] <= y <= item['y'][1] for item in ignored):
                        pred.append(layer['bottom_point_px'])
            pairs = ordered_match(ref['contacts'], pred, lambda r, p: abs(r['center_y_px']-p[1]), tolerance)
            matched = len(pairs)
            rows.append(dict(number=ref['number'], reference=len(ref['contacts']), predicted=len(pred), matched=matched,
                             missing=len(ref['contacts'])-matched, unmatched_output=len(pred)-matched))
        totals = {key: sum(r[key] for r in rows) for key in ['reference', 'predicted', 'matched', 'missing', 'unmatched_output']}
        reports.append(dict(tolerance_px=tolerance, **totals, wells=rows))
    return dict(expert_verified=False, labels_sha256=hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest(),
                lithology_accuracy=None, note='Agent visual geometric labels; no validated dataset lithology ground truth.', tolerances=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--class-map', type=Path, required=True)
    parser.add_argument('--manual-dataset', type=Path, required=True)
    args = parser.parse_args()
    ref, excluded = read_reference(args.reference)
    old = json.loads(args.class_map.read_text())
    mapping = old['class_name_correspondence']
    labels = json.loads(args.manual_dataset.read_text())
    report = dict(reference=str(args.reference), reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  excluded_reference_tail=excluded, class_name_correspondence=mapping, organizer={}, dataset={})
    for variant in ['baseline', 'sampling', 'context', 'all']:
        for case, evaluator in [('organizer', lambda r: organizer_metrics(r, ref, mapping)),
                                ('dataset', lambda r: dataset_metrics(r, labels))]:
            path = args.runs / case / variant / 'result.json'
            if path.exists():
                report[case][variant] = evaluator(json.loads(path.read_text()))
    write(args.runs / 'evaluation.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
