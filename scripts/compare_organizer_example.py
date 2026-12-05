"""Read-only comparison of a Result snapshot with the organizer example XLSX.

Run with a Python environment containing openpyxl. The reference is evaluation
input only; it is never passed to section_engine. No workbook is written.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

from openpyxl import load_workbook


def ordered_match(reference, predicted, distance, tolerance):
    """Maximize ordered one-to-one matches, then minimize their total error."""
    @lru_cache(None)
    def solve(i, j):
        if i == len(reference) or j == len(predicted):
            return 0, 0., ()
        options = [solve(i + 1, j), solve(i, j + 1)]
        error = distance(reference[i], predicted[j])
        if error is not None and error <= tolerance + 1e-9:
            n, cost, pairs = solve(i + 1, j + 1)
            options.append((n + 1, cost + error, ((i, j, error),) + pairs))
        return min(options, key=lambda item: (-item[0], item[1], item[2]))
    return list(solve(0, 0)[2])


def read_reference(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook['Sheet1']
    if sheet['A1'].value != 'Номер скважины' or sheet['D1'].value != 'Абсолютная отметка подошвы слоя 1':
        raise ValueError('Unexpected organizer template; column mapping needs review')
    rows = []
    for row in sheet.iter_rows(min_row=2):
        if row[0].value is None:
            continue
        number = str(row[0].value)
        if any(r['number'] == number for r in rows):
            raise ValueError('Duplicate reference well number')
        collar = float(row[1].value)
        layers = []
        upper = collar
        for column in range(3, 39, 2):
            bottom, description = row[column], row[column + 1]
            if bottom.value is None and description.value is None:
                continue
            if bottom.value is None or description.value is None:
                raise ValueError(f'Incomplete layer pair: {bottom.coordinate}')
            z = float(bottom.value)
            if z >= upper:
                raise ValueError(f'Non-descending reference: {bottom.coordinate}')
            layers.append({'top_elevation_m': upper, 'bottom_elevation_m': z,
                'description': str(description.value), 'bottom_cell': bottom.coordinate,
                'description_cell': description.coordinate})
            upper = z
        ore = []
        if row[39].value is not None or row[40].value is not None:
            if row[39].value is None or row[40].value is None:
                raise ValueError('Incomplete AN/AO ore endpoint pair')
            top, bottom = float(row[39].value), float(row[40].value)
            if not 0 <= top < bottom:
                raise ValueError('AN/AO cannot be interpreted as increasing depths')
            ore.append({'top_depth_m': top, 'bottom_depth_m': bottom,
                'grade_class': 'gte_0_01_percent', 'cells': [row[39].coordinate, row[40].coordinate]})
        rows.append({'number': number, 'row': row[0].row, 'collar_elevation_m': collar,
            'water_elevation_m': row[2].value, 'layers': layers, 'ore': ore})
    source = {'sheet': sheet.title, 'range': sheet.calculate_dimension(),
        'ore_header_AN1': sheet['AN1'].value, 'ore_header_AO1': sheet['AO1'].value}
    workbook.close()
    return rows, source


def field_value(item, name):
    return item[name]['value'] if item is not None else None


def boundary_distance(a, b):
    z = b['bottom_elevation_m']
    return None if z is None else abs(a['bottom_elevation_m'] - z)


def interval_distance(a, b):
    if b['top_elevation_m'] is None or b['bottom_elevation_m'] is None:
        return None
    return max(abs(a[k] - b[k]) for k in ('top_elevation_m', 'bottom_elevation_m'))


def ore_distance(a, b):
    if b['top_depth_m'] is None or b['bottom_depth_m'] is None:
        return None
    return max(abs(a[k] - b[k]) for k in ('top_depth_m', 'bottom_depth_m'))


def compare(reference, result, tolerances):
    records = []
    for ref in reference:
        choices = [w for w in result['wells'] if str(field_value(w, 'number')) == ref['number']]
        if len(choices) > 1:
            raise ValueError(f"Duplicate output number {ref['number']}; ambiguous alignment")
        well = choices[0] if choices else None
        fields = []
        for key in ('number', 'collar_elevation_m', 'water_elevation_m'):
            expected = ref[key]
            actual = field_value(well, key)
            error = None if key == 'number' or expected is None or actual is None else actual - expected
            correct = (str(actual) == expected if key == 'number' else
                actual == expected if actual is None or expected is None else abs(error) <= 1e-6)
            fields.append({'field': key, 'expected': expected, 'actual': actual,
                'error_m': error, 'correct': correct})
        layers = [] if well is None else [{
            'id': layer['id'], 'top_elevation_m': field_value(layer, 'top_elevation_m'),
            'bottom_elevation_m': field_value(layer, 'bottom_elevation_m'),
            'description': field_value(layer, 'lithology_description'),
            'top_point_px': layer['top_point_px'], 'bottom_point_px': layer['bottom_point_px'],
        } for layer in well['layers']]
        ore = [] if well is None else [{
            'id': item['id'], 'top_depth_m': field_value(item, 'top_depth_m'),
            'bottom_depth_m': field_value(item, 'bottom_depth_m'),
            'grade_class': field_value(item, 'grade_class'),
        } for item in well['ore_intervals']]
        metrics = []
        for tolerance in tolerances:
            pairs = ordered_match(ref['layers'], layers, boundary_distance, tolerance)
            intervals = ordered_match(ref['layers'], layers, interval_distance, tolerance)
            ore_pairs = ordered_match(ref['ore'], ore, ore_distance, tolerance)
            metrics.append({'tolerance_m': tolerance,
                'boundary_matches': [{'reference_index': i + 1, 'output_index': j + 1,
                    'absolute_error_m': e, 'reference_cell': ref['layers'][i]['bottom_cell']}
                    for i, j, e in pairs],
                'boundary_mae_matched_only_m': statistics.mean(e for _, _, e in pairs) if pairs else None,
                'whole_interval_geometry_matches': len(intervals),
                'whole_interval_and_description_matches': sum(
                    ref['layers'][i]['description'] == layers[j]['description'] for i, j, _ in intervals),
                'ore_geometry_matches': [{'reference_index': i + 1, 'output_index': j + 1,
                    'max_endpoint_error_m': e, 'top_error_m': ore[j]['top_depth_m'] - ref['ore'][i]['top_depth_m'],
                    'bottom_error_m': ore[j]['bottom_depth_m'] - ref['ore'][i]['bottom_depth_m'],
                    'class_correct': ore[j]['grade_class'] == ref['ore'][i]['grade_class']}
                    for i, j, e in ore_pairs],
            })
        positional = []
        for i, layer in enumerate(ref['layers']):
            candidate = layers[i] if i < len(layers) else None
            z = candidate['bottom_elevation_m'] if candidate else None
            description = candidate['description'] if candidate else None
            positional.append({'layer': i + 1, 'reference_cell': layer['bottom_cell'],
                'expected_bottom_m': layer['bottom_elevation_m'], 'actual_bottom_m': z,
                'error_m': None if z is None else z - layer['bottom_elevation_m'],
                'expected_description': layer['description'], 'actual_description': description,
                'description_correct': description == layer['description']})
        records.append({'number': ref['number'], 'source_row': ref['row'], 'matched': well is not None,
            'fields': fields, 'reference_layers': ref['layers'], 'output_layers': layers,
            'reference_ore': ref['ore'], 'output_ore': ore, 'metrics': metrics,
            'by_column': positional,
            'collar_elevation_m': ref['collar_elevation_m'],
            'output_total_depth_m': field_value(well, 'total_depth_m'),
            'axis': well['axis'] if well else None})
    totals = {'reference_wells': len(reference), 'matched_wells': sum(r['matched'] for r in records),
        'extra_output_wells': [w['number']['value'] for w in result['wells']
            if str(w['number']['value']) not in {r['number'] for r in reference}],
        'basic_fields': sum(len(r['fields']) for r in records),
        'basic_fields_correct': sum(f['correct'] for r in records for f in r['fields']),
        'reference_layer_bottoms': sum(len(r['reference_layers']) for r in records),
        'output_layer_bottoms': sum(len(r['output_layers']) for r in records),
        'output_layers_with_description': sum(l['description'] is not None for r in records for l in r['output_layers']),
        'reference_ore_intervals': sum(len(r['reference_ore']) for r in records),
        'output_ore_candidates': sum(len(r['output_ore']) for r in records),
        'output_ore_with_grade': sum(o['grade_class'] is not None for r in records for o in r['output_ore']),
        'tolerances': []}
    for k, tolerance in enumerate(tolerances):
        selected = [r['metrics'][k] for r in records]
        pairs = [p for m in selected for p in m['boundary_matches']]
        totals['tolerances'].append({'tolerance_m': tolerance, 'matched_bottoms': len(pairs),
            'matched_reference_fraction': len(pairs) / totals['reference_layer_bottoms'],
            'matched_output_fraction': len(pairs) / totals['output_layer_bottoms'] if totals['output_layer_bottoms'] else None,
            'mae_matched_only_m': statistics.mean(p['absolute_error_m'] for p in pairs) if pairs else None,
            'whole_interval_geometry_matches': sum(m['whole_interval_geometry_matches'] for m in selected),
            'whole_interval_and_description_matches': sum(m['whole_interval_and_description_matches'] for m in selected),
            'ore_geometry_matches': sum(len(m['ore_geometry_matches']) for m in selected),
            'ore_geometry_and_class_matches': sum(p['class_correct'] for m in selected for p in m['ore_geometry_matches'])})
    return {'totals': totals, 'wells': records}


def write_report(report, output):
    t = report['totals']
    legend_ids=report.get('provenance',{}).get('legend_ids')
    legend_note=('Каталог легенды не выбран.' if legend_ids==[] else
        'Выбранные каталоги: '+', '.join(legend_ids)+'.' if legend_ids else
        'Сведения о выбранном каталоге в этом снимке не сохранены.')
    lines = ['# Сравнение с примером организаторов', '',
        'Один исходный JPG, шесть скважин. Повторный автоматический прогон с ручным ROI профиля; '
        'Excel использован только после извлечения для оценки. '+legend_note+' '
        'Это известный пример разработки, не независимый тест.', '',
        f"Базовые поля A–C: {t['basic_fields_correct']}/{t['basic_fields']}. "
        'Полная глубина и глубина воды отдельными колонками в Excel не заданы и в этот счёт не входят.', '',
        '| Скважина | Номер/устье/вода | Подошв в Excel | На выходе | Сопоставлено ±1 м | Целых интервалов ±1 м |',
        '|---|---:|---:|---:|---:|---:|']
    for row in report['wells']:
        m = next(m for m in row['metrics'] if m['tolerance_m'] == 1.)
        correct = sum(f['correct'] for f in row['fields'])
        lines.append(f"| {row['number']} | {correct}/3 | {len(row['reference_layers'])} | "
            f"{len(row['output_layers'])} | {len(m['boundary_matches'])} | {m['whole_interval_geometry_matches']} |")
    lines += ['', '## Геометрия слоёв', '',
        'Сопоставление сохраняет порядок, использует каждый контакт не более одного раза и максимизирует '
        'число совпадений в допуске; затем минимизирует ошибку. Названия не участвуют в подборе пары. '
        'Отдельно проверяются оба края целого интервала: совпавшая подошва не доказывает правильность слоя.', '',
        '| Допуск, м | Сопоставлено подошв | Доля эталона | Доля выхода | MAE только совпавших, м | Целых интервалов |',
        '|---:|---:|---:|---:|---:|---:|']
    for m in t['tolerances']:
        mae = '—' if m['mae_matched_only_m'] is None else f"{m['mae_matched_only_m']:.3f}"
        fraction = '—' if m['matched_output_fraction'] is None else f"{m['matched_output_fraction']:.1%}"
        lines.append(f"| {m['tolerance_m']:g} | {m['matched_bottoms']}/{t['reference_layer_bottoms']} | "
            f"{m['matched_reference_fraction']:.1%} | {fraction} | {mae} | {m['whole_interval_geometry_matches']} |")
    lines += ['', 'MAE считается лишь по совпавшим подошвам и не описывает пропущенные слои. '
        'Последняя подошва нашего результата — забой, а последняя заполненная подошва Excel '
        'на этих строках выше забоя. Поэтому несопоставленный выход не объявляется геологически ложным '
        'контактом без проверки; здесь проверяется соответствие именно таблице.', '',
        '## Литология', '',
        f"В Excel {t['reference_layer_bottoms']} описаний. На выходе названия заполнены у "
        f"{t['output_layers_with_description']} интервалов. Полные строки со слоями не восстановлены.", '',
        '## Руда', '',
        'AN/AO интерпретированы как верхняя/нижняя глубины одного интервала на строку. '
        'У AO1 нет заголовка, поэтому числовое сравнение ниже условно на этой интерпретации. '
        'Заголовок AN1 задаёт класс ≥0.01%. Пустые ячейки не использованы как подтверждённое отсутствие руды.', '',
        f"Эталон: {t['reference_ore_intervals']} интервала; выход: {t['output_ore_candidates']} кандидата, "
        f"с определённым классом — {t['output_ore_with_grade']}.", '',
        '| Скважина | Excel: глубина, м | Наш кандидат, м | Ошибка верх/низ, м | Класс |',
        '|---|---|---|---|---|']
    for row in report['wells']:
        if not row['reference_ore'] and not row['output_ore']:
            continue
        ref = row['reference_ore'][0] if row['reference_ore'] else None
        pred = row['output_ore'][0] if row['output_ore'] else None
        def interval(o):
            return '—' if o is None else f"{o['top_depth_m']:.3f}–{o['bottom_depth_m']:.3f}"
        error = '—' if ref is None or pred is None else (
            f"{pred['top_depth_m']-ref['top_depth_m']:+.3f} / {pred['bottom_depth_m']-ref['bottom_depth_m']:+.3f}")
        grade = 'не определён' if pred is None or pred['grade_class'] is None else pred['grade_class']
        lines.append(f"| {row['number']} | {interval(ref)} | {interval(pred)} | {error} | {grade} |")
    lines += ['', '## Что сохранено', '',
        '- `comparison.json`: все числа, происхождение, соответствия и разницы по ячейкам.',
        '- `DETAILS.md`: отдельная сверка каждой из 78 эталонных подошв и базовых полей.',
        '- `comparison.png` / `comparison.svg`: сравнение подошв по глубине для шести скважин, если выполнен plot-скрипт.',
        '- `result.json`, `diagnostics.json`, `overlay.png`, `patches/`: независимый автоматический выход ядра.', '',
        'Исходный JPG и XLSX не изменялись. Метрики допуска — диагностические, не официальная методика соревнования.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def write_details(report, output):
    lines = ['# Подробная сверка шести скважин', '',
        'Все значения взяты из независимого результата ядра и исходного Excel. '
        'Для подошв выбран допуск ±1 м; это диагностика, а не официальный критерий. '
        'Сопоставление по геометрии допускает пропуски, поэтому номер найденного интервала '
        'может отличаться от номера слоя в Excel. Буквальное сравнение по позиции также сохранено '
        'в comparison.json → wells → by_column.', '']
    for row in report['wells']:
        lines += [f"## Скважина {row['number']} — строка {row['source_row']} Excel", '',
            '| Поле | Excel | Ядро | Совпало |', '|---|---:|---:|---|']
        names = {'number': 'Номер', 'collar_elevation_m': 'Устье, м', 'water_elevation_m': 'Отметка воды, м'}
        for field in row['fields']:
            lines.append(f"| {names[field['field']]} | {field['expected']} | {field['actual']} | "
                f"{'да' if field['correct'] else 'нет'} |")
        metrics = next(m for m in row['metrics'] if m['tolerance_m'] == 1.)
        matches = {p['reference_index']: p for p in metrics['boundary_matches']}
        lines += ['', '| Слой Excel | Ячейка | Подошва Excel, м | Интервал ядра | Подошва ядра, м | Ошибка, м | Описание Excel |',
            '|---:|---|---:|---:|---:|---:|---|']
        for i, layer in enumerate(row['reference_layers'], 1):
            pair = matches.get(i)
            if pair is None:
                number, predicted, error = '—', 'пропуск в допуске', '—'
            else:
                number = pair['output_index']
                z = row['output_layers'][number - 1]['bottom_elevation_m']
                predicted, error = f'{z:.3f}', f"{z-layer['bottom_elevation_m']:+.3f}"
            description = layer['description'].replace('|', '\\|')
            lines.append(f"| {i} | {layer['bottom_cell']} | {layer['bottom_elevation_m']:.3f} | "
                f"{number} | {predicted} | {error} | {description} |")
        matched_output = {p['output_index'] for p in metrics['boundary_matches']}
        unmatched = [(i, l['bottom_elevation_m']) for i, l in enumerate(row['output_layers'], 1)
            if i not in matched_output]
        lines += ['', 'Подошвы ядра без пары в эталоне ±1 м: ' + (
            '; '.join(f'интервал {i}: {z:.3f} м' if z is not None else f'интервал {i}: null'
                for i, z in unmatched) or 'нет') + '.', '',
            'Все названия на выходе: ' + ', '.join(str(l['description']) for l in row['output_layers']) + '.', '']
    (output / 'DETAILS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    reference, metadata = read_reference(args.reference)
    result = json.loads(args.result.read_text())
    report = compare(reference, result, [.1, .5, 1., 2., 5.])
    report['provenance'] = {'reference': str(args.reference.resolve()), 'reference_sha256': digest,
        'result': str(args.result.resolve()), 'result_sha256': hashlib.sha256(args.result.read_bytes()).hexdigest(),
        'source': metadata, 'protocol': 'Known development example; manual profile ROI. '
        'Excel was not supplied to inference. No independent benchmark claim.'}
    diagnostic_path=args.result.with_name('diagnostics.json')
    if diagnostic_path.exists():
        diagnostic=json.loads(diagnostic_path.read_text())
        records=diagnostic.get('candidates',[]) if isinstance(diagnostic,dict) else diagnostic
        report['provenance']['legend_ids']=sorted({r['legend_id'] for r in records
            if r.get('kind')=='ore' and r.get('legend_id')})
    if hashlib.sha256(args.reference.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Reference changed during evaluation')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    write_report(report, args.output)
    write_details(report, args.output)
    print(json.dumps(report['totals'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
