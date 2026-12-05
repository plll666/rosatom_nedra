"""Оценка классификатора штриховок с исключением целой скважины, CPU/offline."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, TypeAdapter

from ..evaluation.metrics import normalize
from ..layers import RockTemplates, glyphs, ink
from ..legend import LITHOLOGIES


class Patch(BaseModel):
    image: str
    well: str = Field(min_length=1)
    lithology: str
    bbox: tuple[int, int, int, int]


def evaluate_patches(manifest: Path) -> dict:
    entries = TypeAdapter(list[Patch]).validate_json(manifest.read_text(encoding='utf-8'))
    classes = {normalize(name) for name in LITHOLOGIES}
    samples = []
    used = set()
    for entry in entries:
        name = normalize(entry.lithology)
        if name not in classes:
            raise ValueError(f'Нет в каталоге: {entry.lithology}')
        path = (manifest.parent / entry.image).resolve()
        key = (path, entry.bbox)
        if key in used:
            raise ValueError(f'Повтор фрагмента: {key}')
        used.add(key)
        left, top, right, bottom = entry.bbox
        with Image.open(path) as image:
            if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                raise ValueError(f'Координаты вне изображения: {key}')
            patch = np.asarray(image.crop(entry.bbox).convert('RGB'))
        samples.append((entry.well, name, patch, glyphs(ink(patch))))

    wells = {well for well, *_ in samples}
    if len(wells) < 2:
        raise ValueError('Для оценки нужны размеченные фрагменты как минимум двух скважин.')
    by_class = defaultdict(Counter)
    folds = []
    for well in sorted(wells):
        training = [(name, features) for origin, name, _, features in samples if origin != well and len(features)]
        templates = RockTemplates(samples=training)
        available = {name for name, _ in training}
        counts = Counter()
        for origin, name, patch, _ in samples:
            if origin != well:
                continue
            ranked = [item['name'] for item in templates.rank(patch)]
            result = {'patches': 1, 'covered': int(name in available), 'top1': int(ranked[:1] == [name]),
                      'top3': int(name in ranked)}
            counts.update(result)
            by_class[name].update(result)
        folds.append({'well': well, 'training_patches': len(training), **counts})

    eligible = {name: counts for name, counts in by_class.items() if counts['patches'] >= 5}
    support = sum(counts['patches'] for counts in eligible.values())
    top1 = sum(counts['top1'] for counts in eligible.values()) / support if support else None
    top3 = sum(counts['top3'] for counts in eligible.values()) / support if support else None
    classes_with_templates = len({name for _, name, _, features in samples if len(features)})
    return {'catalog_classes': len(classes), 'classes_with_templates': classes_with_templates,
            'eligible_classes': len(eligible), 'eligible_patches': support, 'top1': top1, 'top3': top3,
            'acceptance_passed': classes_with_templates >= 30 and top1 is not None and top1 >= .85 and top3 >= .95,
            'by_class': dict(by_class), 'folds': folds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        report = evaluate_patches(args.manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
