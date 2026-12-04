"""Run the current offline extractor against frozen references."""

import argparse
import json
from html import escape
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..evaluation.annotation import Annotation
from ..evaluation.metrics import evaluate
from ..export_xlsx import read_workbook
from ..geometry import annotation_from_ocr, calibrate
from ..models import TableData
from ..pipeline import run_with_evidence


def dataset_entries(root: Path) -> list[dict]:
    manifest = root / 'manifest.json'
    if manifest.exists():
        groups = json.loads(manifest.read_text(encoding='utf-8'))['directories']
        return [dict(sheet, image=folder / sheet['image'], reference=folder / sheet['reference'],
                     legend=group.get('legend'))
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


def evaluate_dataset(root: Path) -> tuple[dict, float]:
    entries = dataset_entries(root)
    if not entries:
        raise ValueError('Не найдено пар «изображение + эталон»')
    samples, sheets, geometry_checks = [], [], []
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
            prediction, _, evidence = run_with_evidence(source)
            samples.append((reference, prediction, {}))
            image_name = image.relative_to(root).as_posix()
            sheets.append({'image': image_name, 'page': page,
                           'reference': reference_path.relative_to(root).as_posix(), 'legend': entry.get('legend')})
            anchors = annotation_from_ocr(evidence, page)
            calibrated = {well.number: well for well in calibrate(anchors, reference).wells} if anchors else {}
            for row in reference.boreholes:
                well = calibrated.get(row.number)
                geometry_checks.append({'image': image_name, 'page': page, 'number': row.number,
                                        'm_per_px': well.m_per_px if well else None,
                                        'water_residual_m': well.water_residual_m if well else None})
    report = evaluate(samples)
    report['sheets'] = sheets
    report['extractor'] = 'ocr-baseline'
    residuals = [well['water_residual_m'] for well in geometry_checks if well['water_residual_m'] is not None]
    report['geometry'] = {'tolerance_m': .5, 'reference_wells': len(geometry_checks), 'checked_wells': len(residuals),
                          'within_tolerance': sum(abs(value) <= .5 for value in residuals),
                          'rms_m': sqrt(sum(value ** 2 for value in residuals) / len(residuals)) if residuals else None,
                          'wells': geometry_checks}
    report['not_implemented'] = ['lithology', 'boundaries', 'ore']
    return report, perf_counter() - started


def write_report(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
    (output / 'report.json').write_text(text + '\n', encoding='utf-8')
    lithology = report['lithology']
    rows = ''.join(f'<tr><th>{escape(name)}</th><td>{count["reference"]}</td>'
                   f'<td>{count["predicted"]}</td><td>{count["top1"]}</td><td>{count["top3"]}</td></tr>'
                   for name, count in sorted(lithology['by_class'].items()))
    score = report['characters']['score']
    characters = 'не проверено' if score is None else f'{score:.2%}'
    geometry = report['geometry']
    (output / 'report.html').write_text(
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Оценка извлечения</title>'
        '<style>body{font:16px system-ui;margin:2rem;max-width:76rem}th,td{text-align:left;padding:.35rem}'
        'table{border-collapse:collapse}tr{border-bottom:1px solid #ddd}</style>'
        f'<h1>Оценка базового OCR</h1><p>Числовые символы: {characters}.</p>'
        f'<p>Автоматическая геометрия, контроль по воде: {geometry["within_tolerance"]} из '
        f'{geometry["reference_wells"]} скважин в допуске ±0,5 м; проверено {geometry["checked_wells"]}.</p>'
        f'<p>Классы литологии: {lithology["predicted_classes"]} извлечено, '
        f'{lithology["reference_classes"]} в эталоне.</p>'
        '<p>Литология, границы и оруднение: алгоритмы не реализованы; '
        'пропуски учтены в сквозной оценке. Качество классификатора не проверено.</p>'
        '<table><thead><tr><th>Класс эталона</th><th>Слоёв</th><th>Предсказаний</th>'
        f'<th>Верно top-1</th><th>Верно top-3</th></tr></thead><tbody>{rows}</tbody></table>'
        f'<details><summary>Полные метрики</summary><pre>{escape(text)}</pre></details></html>', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/evaluation'))
    args = parser.parse_args()
    report, seconds = evaluate_dataset(args.dataset.resolve())
    write_report(report, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Elapsed: {seconds:.2f} s; reports: {args.output}')


if __name__ == '__main__':
    main()
