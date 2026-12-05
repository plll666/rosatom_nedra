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


def identify_ore_legend(proposals: dict[str, list[dict]], labels: list[Label]) -> OreLegend | None:
    intervals = [item for items in proposals.values() for item in items]
    if not intervals:
        return None
    metro_conflicts = [item for item in intervals
                       if (item['color'] == 'red') != (item['metre_percent'] >= .075)]
    explicit_metro_threshold = any('метропроцент' in label.text.casefold()
                                   and re.search(r'0[.,]075\b', label.text) for label in labels)
    if explicit_metro_threshold:
        return 'annex-66'
    # Зелёные интервалы с содержанием ≥0,01% и малым метропроцентом отличают приложение 66.
    metro_support = any(item['color'] == 'green' and item['grade'] >= .01
                        and item['metre_percent'] < .075 for item in intervals)
    if metro_conflicts and not metro_support:
        return 'annex-10'
    if not metro_conflicts and metro_support and len(intervals) >= 2:
        return 'annex-66'
    return None


def extract_ore(image: np.ndarray, labels: list[Label], table: TableData, anchors: list[AnnotatedWell],
                units: dict[str, int], legend: OreLegend | None = None) -> tuple[dict[str, list[dict]], OreLegend | None]:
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
        proposal = {'top': top, 'bottom': bottom, 'thickness': thickness, 'grade': grade,
                    'metre_percent': metre_percent, 'color': color, 'field': None, 'filled': False,
                    'text': label.text, 'confidence': label.confidence,
                    'bbox': [label.left, label.top, label.right, label.bottom]}
        group = proposals.setdefault(number, [])
        if not any((item['top'], item['bottom'], item['color']) == (top, bottom, color) for item in group):
            group.append(proposal)

    legend = legend or identify_ore_legend(proposals, labels)
    for row in table.boreholes:
        row.ore_legend = legend
        options = proposals.get(row.number, [])
        for item in options:
            is_red = item['color'] == 'red'
            if legend == 'annex-10' or (legend == 'annex-66' and is_red == (item['metre_percent'] >= .075)):
                item['field'] = ORE_FIELDS[0 if is_red else 1]
        for field in ORE_FIELDS:
            matching = [item for item in options if item['field'] == field]
            if len(matching) == 1:
                item = matching[0]
                setattr(row, field, UraniumInterval(top=item['top'], bottom=item['bottom']))
                item['filled'] = True
    return proposals, legend
