"""Подписи оруднения: сверка числовых глубин и цвета у ствола."""

import re

import numpy as np

from .anchors import Label
from .evaluation.annotation import AnnotatedWell
from .models import OreLegend, TableData, UraniumInterval

NUMBER = r'\d{1,3}(?:\.\d{1,5})?'
INTERVAL_LABEL = re.compile(r'\s*[-–—]\s*'.join([f'({NUMBER})'] * 5))
ORE_FIELDS = ('uranium_001', 'uranium_below_001')


def ore_labels(legend: OreLegend | None) -> tuple[str, str]:
    if legend == 'annex-66':
        return 'метропроцент ≥ 0,075', 'метропроцент < 0,075'
    return '≥ 0,01%', '< 0,01%'


def contour_colors(image: np.ndarray, well: AnnotatedWell, interval: tuple[float, float], unit: int) -> set[str]:
    mouth, bottom = well.mouth, well.bottom
    depth = float(bottom.text)
    pixels_per_metre = (bottom.y - mouth.y) / depth
    tolerance = max(2, round(.5 * pixels_per_metre))
    colors = {'red', 'green'}
    for boundary in interval:
        fraction = boundary / depth
        x = round(mouth.x + (bottom.x - mouth.x) * fraction)
        y = round(mouth.y + (bottom.y - mouth.y) * fraction)
        start = max(0, x + max(2, round(.1 * unit)))
        end = min(image.shape[1], x + max(6, round(.6 * unit)))
        patch = image[max(0, y - tolerance):y + tolerance + 1, start:end].astype(np.int16)
        if patch.size == 0:
            return set()
        red, green, blue = patch.transpose(2, 0, 1)
        masks = {'red': (red - green > 50) & (red - blue > 40) & (red > 120),
                 'green': (green - red > 45) & (green - blue > 35) & (green > 110)}
        colors.intersection_update(name for name, mask in masks.items() if mask.mean(axis=1).max() >= .7)
    return colors


def extract_ore(image: np.ndarray, labels: list[Label], table: TableData, anchors: list[AnnotatedWell],
                units: dict[str, int], legend: OreLegend | None) -> dict[str, list[dict]]:
    proposals: dict[str, list[dict]] = {}
    for label in labels:
        match = INTERVAL_LABEL.fullmatch(label.text)
        if not match:
            continue
        top, bottom, thickness, grade, metre_percent = map(float, match.groups())
        if not (0 <= top < bottom and abs(bottom - top - thickness) <= .06 and 0 < grade <= 100):
            continue

        candidates = []
        for well in anchors:
            unit = units[well.number]
            if (not well.mouth or not well.bottom or not well.bottom.text or well.bottom.y <= well.mouth.y
                    or bottom > float(well.bottom.text) + .5 or abs(label.x - well.bottom.x) > 6 * unit
                    or not well.mouth.y < (label.top + label.bottom) / 2 < well.bottom.y + 26 * unit):
                continue
            colors = contour_colors(image, well, (top, bottom), unit)
            if len(colors) == 1:
                candidates.append((well.number, next(iter(colors))))
        if len(candidates) != 1:
            continue

        number, color = candidates[0]
        expected_color = None
        if legend == 'annex-10':
            # В подписи указано среднее содержание, а цвет кодирует бортовое.
            expected_color = color
        elif legend == 'annex-66':
            expected_color = 'red' if metre_percent >= .075 else 'green'
        field = ('uranium_001' if color == 'red' else 'uranium_below_001') if expected_color == color else None
        proposal = {'top': top, 'bottom': bottom, 'thickness': thickness, 'grade': grade,
                    'metre_percent': metre_percent, 'color': color, 'field': field, 'filled': False,
                    'text': label.text, 'confidence': label.confidence,
                    'bbox': [label.left, label.top, label.right, label.bottom]}
        group = proposals.setdefault(number, [])
        if not any((item['top'], item['bottom'], item['color']) == (top, bottom, color) for item in group):
            group.append(proposal)

    for row in table.boreholes:
        for field in ORE_FIELDS:
            options = [item for item in proposals.get(row.number, []) if item['field'] == field]
            if len(options) == 1:
                item = options[0]
                setattr(row, field, UraniumInterval(top=item['top'], bottom=item['bottom']))
                item['filled'] = True
    return proposals
