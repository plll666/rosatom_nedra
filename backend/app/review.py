"""Неблокирующая проверка геологических несоответствий в текущей таблице."""

from collections import Counter

from .evaluation.annotation import Annotation
from .models import OreLegend, TableData
from .ore import ORE_FIELDS, ore_labels

TOLERANCE_M = .5


def review_table(table: TableData, annotation: Annotation | None = None,
                 legend: OreLegend | None = None) -> list[dict[str, str | int]]:
    issues = []
    numbers = Counter(well.number for well in table.boreholes)
    depths = {}
    for position in annotation.wells if annotation else ():
        if position.bottom and position.bottom.text:
            try:
                depth = float(position.bottom.text.replace(',', '.'))
            except ValueError:
                continue
            if 0 < depth < float('inf'):
                depths[position.number] = depth

    for index, well in enumerate(table.boreholes):
        def flag(field: str, message: str) -> None:
            issues.append({'index': index, 'number': well.number, 'field': field, 'message': message})

        mouth, water = well.mouth_elevation, well.water_elevation
        depth = depths.get(well.number)
        if numbers[well.number] > 1:
            flag('number', 'Номер скважины встречается несколько раз.')
        if mouth is not None and water is not None:
            if water > mouth + TOLERANCE_M:
                flag('water', 'Отметка воды выше устья. Проверьте отметку или наличие напора.')
            if depth is not None and mouth - water > depth + TOLERANCE_M:
                flag('water', 'Отметка воды ниже забоя.')

        upper = mouth
        for layer_index, layer in enumerate(well.layers, start=1):
            bottom = layer.bottom_elevation
            if bottom is None:
                continue
            if upper is not None and bottom >= upper:
                flag(f'layer-{layer_index}', f'Слой {layer_index}: подошва не ниже кровли.')
            if depth is not None and mouth is not None and mouth - bottom > depth + TOLERANCE_M:
                flag(f'layer-{layer_index}', f'Слой {layer_index}: подошва ниже забоя.')
            upper = bottom

        for field, label in zip(ORE_FIELDS, ore_labels(well.ore_legend or legend)):
            interval = getattr(well, field)
            top, bottom = interval.top, interval.bottom
            if top is not None and bottom is not None and not 0 <= top < bottom:
                flag(field, f'Интервал {label}: проверьте порядок и глубины границ.')
            if depth is not None and any(value is not None and value > depth + TOLERANCE_M for value in (top, bottom)):
                flag(field, f'Интервал {label}: граница ниже забоя.')
    return issues
