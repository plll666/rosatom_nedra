"""Run the current offline extractor against frozen references."""

import argparse
import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..evaluation.annotation import Annotation
from ..evaluation.geometry import SheetDatum, check_geometry, check_sheet_datum, summarize_geometry
from ..evaluation.metrics import evaluate, lithology_rankings
from ..export_xlsx import read_workbook
from ..geometry import annotation_from_ocr
from ..legend import SOURCES
from ..models import OreLegend, TableData
from ..pipeline import run_with_evidence


def dataset_entries(root: Path) -> list[dict]:
    manifest = root / 'manifest.json'
    if manifest.exists():
        groups = json.loads(manifest.read_text(encoding='utf-8'))['directories']
        return [dict(sheet, image=folder / sheet['image'], reference=folder / sheet['reference'],
                      legend=group.get('legend'), anchors=folder / sheet['anchors'] if 'anchors' in sheet else None)
                for group in groups for folder in [root / group['path']] for sheet in group['sheets']]
    entries = []
    for image in sorted(root.iterdir()):
        if image.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.pdf'}:
            continue
        references = [image.with_suffix(ext) for ext in ('.xlsx', '.json') if image.with_suffix(ext).is_file()]
        if len(references) > 1:
            raise ValueError(f'{image.name}: укажите нужный эталон в manifest.json')
        if references:
            entries.append({'image': image, 'reference': references[0]})
    return entries


def read_reference(path: Path) -> tuple[TableData, int | None]:
    if path.suffix.lower() == '.xlsx':
        return read_workbook(path), None
    data = json.loads(path.read_text(encoding='utf-8'))
    if 'schema_version' in data:
        annotation = Annotation.model_validate(data)
        if annotation.reference is None:
            raise ValueError(f'{path}: не сохранён снимок эталонных значений')
        return annotation.reference, annotation.page
    return TableData.model_validate(data), None


def evaluate_dataset(root: Path, ore_legend_override: OreLegend | None = None) -> tuple[dict, float]:
    entries = dataset_entries(root)
    if not entries:
        raise ValueError('Не найдено пар «изображение + эталон»')
    samples, sheets, geometry_checks, datum_checks = [], [], [], []
    started = perf_counter()
    with TemporaryDirectory() as temporary:
        for entry in entries:
            image, reference_path = entry['image'], entry['reference']
            reference, reference_page = read_reference(reference_path)
            page = entry.get('page', reference_page or 1)
            if reference_page is not None and reference_page != page:
                raise ValueError(f'{reference_path}: номер страницы отличается от манифеста')
            source = image
            if image.suffix.lower() == '.pdf':
                from ..main import render_pdf

                source = Path(temporary) / 'preview.png'
                render_pdf(image, source, page)
            elif page != 1:
                raise ValueError(f'{image}: растровый файл имеет одну страницу')
            legend = entry.get('legend')
            ore_legend = ore_legend_override or (legend if legend in SOURCES else None)
            prediction, _, evidence = run_with_evidence(source, auto_lithology=legend is None or legend in SOURCES,
                                                        ore_legend=ore_legend)
            samples.append((reference, prediction, lithology_rankings(evidence)))
            image_name = image.relative_to(root).as_posix()
            sheets.append({'image': image_name, 'page': page,
                           'reference': reference_path.relative_to(root).as_posix(), 'legend': legend,
                           'ore_legend': ore_legend})
            reviewed_path = entry.get('anchors')
            reviewed = Annotation.model_validate_json(reviewed_path.read_text(encoding='utf-8')) if reviewed_path else None
            for row in check_geometry(reference, annotation_from_ocr(evidence, page), reviewed):
                geometry_checks.append({**row, 'image': image_name, 'page': page,
                                        'raster_width': evidence['width'], 'raster_height': evidence['height'],
                                        'label_evidence': evidence.get('well_labels', {}).get(row['number'])})
            if 'datum' in entry:
                datum = SheetDatum.model_validate(entry['datum'])
                if (datum.width, datum.height) != (evidence['width'], evidence['height']):
                    raise ValueError(f'{image}: горизонт задан для другого размера растра')
                datum_checks.append({'image': image_name, 'page': page, **datum.model_dump(),
                                     'm_per_px': datum.m_per_px, 'wells': check_sheet_datum(datum, reference, reviewed)})
    report = evaluate(samples)
    report['sheets'] = sheets
    report['extractor'] = 'ocr-and-layer-proposals'
    report['geometry'] = summarize_geometry(geometry_checks)
    report['geometry']['sheet_datums'] = datum_checks
    return report, perf_counter() - started


def write_report(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
    (output / 'report.json').write_text(text + '\n', encoding='utf-8')
    lithology = report['lithology']
    boundaries = report['boundaries']
    well_numbers = report['well_numbers']
    ore = report['ore']
    rows = ''.join(f'<tr><th>{escape(name)}</th><td>{count["reference"]}</td>'
                   f'<td>{count["predicted"]}</td><td>{count["top1"]}</td><td>{count["top3"]}</td></tr>'
                   for name, count in sorted(lithology['by_class'].items()))
    score = report['characters']['score']
    characters = 'не проверено' if score is None else f'{score:.2%}'
    geometry = report['geometry']

    def meters(value: float | None) -> str:
        return '—' if value is None else f'{value:.3f}'.replace('.', ',')

    boundary_rows = []
    for well in boundaries['wells']:
        sheet = report['sheets'][well['sheet_index']]
        missed = '; '.join(map(meters, well['missed_elevations_m'])) or '—'
        extra = '; '.join(map(meters, well['extra_elevations_m'])) or '—'
        boundary_rows.append(
            f'<tr><td>{escape(sheet["image"])}, стр. {sheet["page"]}</td>'
            f'<th>{escape(well["reference_number"] or "—")} / {escape(well["predicted_number"] or "—")}</th>'
            f'<td>{well["matched"]} / {well["reference"]} / {well["predicted"]}</td><td>{missed}</td><td>{extra}</td></tr>')

    geometry_rows = []
    for well in geometry['wells']:
        passed = well['within_tolerance']
        result = 'не проверено' if passed is None else 'в допуске' if passed else 'выше допуска'
        distances = ' / '.join(meters(well['anchor_distance_px'].get(key)) for key in ('mouth', 'bottom', 'water'))
        geometry_rows.append(
            f'<tr><td>{escape(well["image"])}, стр. {well["page"]}</td><th>{escape(well["number"])}</th>'
            f'<td>{escape(well["water_depth_label"] or "—")}</td>'
            f'<td>{meters(well["water_depth_image_m"])}</td><td>{meters(well["water_depth_reference_m"])}</td>'
            f'<td>{meters(well["water_residual_m"])}</td><td>{meters(well["reviewed_water_residual_m"])}</td>'
            f'<td>{meters(well["water_vertical_offset_px"])}</td><td>{distances}</td><td>{result}</td></tr>')
    acceptance = 'пройдена' if geometry['acceptance_passed'] else 'не пройдена'
    datum_sections = []
    for datum in geometry['sheet_datums']:
        datum_rows = ''.join(
            f'<tr><th>{escape(well["number"])}</th><td>{meters(well["water_y"])}</td>'
            f'<td>{meters(well["water_elevation_datum_m"])}</td><td>{meters(well["water_elevation_reference_m"])}</td>'
            f'<td>{meters(well["datum_minus_reference_m"])}</td></tr>' for well in datum['wells'])
        datum_sections.append(
            f'<h2>Контроль по горизонту листа: {escape(datum["image"])}, стр. {datum["page"]}</h2>'
            f'<p>Горизонт {meters(datum["elevation_m"])} м на Y={datum["y"]:g} px; '
            f'линейка {datum["scale_length_m"]:g} м между X={datum["scale_start_x"]:g} и {datum["scale_end_x"]:g} px. '
            'Пересчёт использует единый масштаб листа и ручные точки видимой линии воды. '
            'Он не использует устье и забой и не входит в автоматическую приёмку.</p>'
            '<table><thead><tr><th>Скважина</th><th>Вода Y, px</th><th>Отметка по горизонту, м</th>'
            '<th>Отметка по XLSX / эталону, м</th><th>Горизонт − эталон, м</th></tr></thead>'
            f'<tbody>{datum_rows}</tbody></table>')
    (output / 'report.html').write_text(
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Оценка извлечения</title>'
        '<style>body{font:16px system-ui;margin:2rem;max-width:76rem}th,td{text-align:left;padding:.35rem}'
        'table{border-collapse:collapse}tr{border-bottom:1px solid #ddd}</style>'
        f'<h1>Оценка распознавания разрезов</h1><p>Числовые символы в номере, устье и отметке воды: {characters}.</p>'
        f'<p>Совпали номера {well_numbers["matched"]} из {well_numbers["reference"]} эталонных скважин; '
        f'строк предложено: {well_numbers["predicted"]}.</p>'
        f'<p>Автоматическая геометрия, контроль по воде: {geometry["within_tolerance"]} из '
        f'{geometry["reference_wells"]} скважин в допуске ±0,5 м; проверено {geometry["checked_wells"]}. '
        f'Общий RMS: {meters(geometry["rms_m"])} м. Приёмка по воде {acceptance}.</p>'
        '<table><thead><tr><th>Лист</th><th>Скважина</th><th>Подпись воды (OCR), м</th><th>Глубина воды по растру, м</th>'
        '<th>Глубина по эталону, м</th><th>Разность (эталон − OCR), м</th>'
        '<th>Разность (эталон − ручные якоря), м</th><th>Смещение линии воды от проекции эталона (вниз +), px</th>'
        '<th>Расстояние между якорями: устье / забой / вода, px</th>'
        '<th>Проверка OCR</th></tr></thead>'
        f'<tbody>{"".join(geometry_rows)}</tbody></table>'
        f'{"".join(datum_sections)}'
         f'<p>Подошвы в допуске ±0,5 м: {boundaries["matched"]} из {boundaries["reference"]} эталонных; '
         f'предложено {boundaries["predicted"]}.</p>'
         '<table><thead><tr><th>Лист</th><th>Скважина (эталон / OCR)</th><th>Совпали / эталон / предложено</th>'
         '<th>Пропущенные отметки, м</th><th>Лишние отметки, м</th></tr></thead>'
         f'<tbody>{"".join(boundary_rows)}</tbody></table>'
         f'<p>Оруднение: совпали обе границы (±0,5 м) у {ore["matched"]} из {ore["reference_intervals"]} интервалов; '
         f'лишних или неверных интервалов: {ore["false_positives"]}. Допущение о легенде указано в полных метриках.</p>'
         f'<p>Кандидаты литологии проверены для {lithology["checked_classes"]} из {lithology["reference_classes"]} '
         'эталонных классов. Пропуски учтены в сквозной оценке.</p>'
        '<table><thead><tr><th>Класс эталона</th><th>Слоёв</th><th>Предсказаний</th>'
        f'<th>Верно top-1</th><th>Верно top-3</th></tr></thead><tbody>{rows}</tbody></table>'
        f'<details><summary>Полные метрики</summary><pre>{escape(text)}</pre></details></html>', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/evaluation'))
    parser.add_argument('--ore-legend', choices=('annex-10', 'annex-66'), help='Явное допущение для проверки оруднения')
    args = parser.parse_args()
    report, seconds = evaluate_dataset(args.dataset.resolve(), args.ore_legend)
    write_report(report, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Elapsed: {seconds:.2f} s; reports: {args.output}')


if __name__ == '__main__':
    main()
