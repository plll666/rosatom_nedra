"""Сравнение извлечённых чисел и литологии с независимым эталоном."""

import re
from collections import Counter, defaultdict
from decimal import Decimal

from ..models import Borehole, Layer, TableData


def edit_counts(expected: str, actual: str) -> tuple[int, int, int]:
    """Левенштейн с детерминированным учётом замен, пропусков, вставок."""
    def add(counts: tuple[int, int, int], index: int) -> tuple[int, int, int]:
        substitutions, deletions, insertions = counts
        return substitutions + (index == 0), deletions + (index == 1), insertions + (index == 2)

    previous = [(0, 0, j) for j in range(len(actual) + 1)]
    for i, left in enumerate(expected, 1):
        current = [(0, i, 0)]
        for j, right in enumerate(actual, 1):
            candidates = (previous[j - 1] if left == right else add(previous[j - 1], 0),
                          add(previous[j], 1), add(current[j - 1], 2))
            current.append(min(candidates, key=sum))
        previous = current
    return previous[-1]


def number_text(value: str | float | None) -> str:
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    return format(Decimal(str(value)).normalize(), 'f')


def normalize(name: str) -> str:
    return ' '.join(re.findall(r'\w+', name.lower().replace('ё', 'е')))


def well_pairs(reference: list[Borehole], predicted: list[Borehole]):
    def elevations(well: Borehole):
        return well.mouth_elevation, well.water_elevation

    remaining = set(range(len(predicted)))
    paired = {}
    reference_numbers = Counter(well.number for well in reference)
    reference_elevations = Counter(elevations(well) for well in reference)
    for index, well in enumerate(reference):
        candidates = [i for i in remaining if predicted[i].number == well.number]
        if len(candidates) == 1 and reference_numbers[well.number] == 1:
            paired[index] = candidates[0]
            remaining.remove(candidates[0])
    for index, well in enumerate(reference):
        values = elevations(well)
        if index in paired or None in values or reference_elevations[values] != 1:
            continue
        candidates = [i for i in remaining if elevations(predicted[i]) == values]
        if len(candidates) == 1:
            paired[index] = candidates[0]
            remaining.remove(candidates[0])
    return [(well, predicted[paired[i]] if i in paired else None) for i, well in enumerate(reference)] + [
        (None, predicted[i]) for i in sorted(remaining)]


def compare_boundaries(reference: list[Layer], prediction: list[Layer], tolerance: float = 0.5) -> dict[int, int]:
    """Максимум пар в допуске, при равенстве — минимум суммарной ошибки."""
    left = sorted((layer.bottom_elevation, i) for i, layer in enumerate(reference) if layer.bottom_elevation is not None)
    right = sorted((layer.bottom_elevation, i) for i, layer in enumerate(prediction) if layer.bottom_elevation is not None)
    previous = [(0.0, ())] * (len(right) + 1)
    for truth, i in left:
        current = [(0.0, ())]
        for j, (guess, k) in enumerate(right, 1):
            options = [previous[j], current[-1]]
            error = abs(truth - guess)
            if error <= tolerance:
                total, pairs = previous[j - 1]
                options.append((total + error, (*pairs, (i, k))))
            current.append(min(options, key=lambda item: (-len(item[1]), item[0], item[1])))
        previous = current
    return dict(previous[-1][1])


def lithology_rankings(evidence: dict) -> dict[str, list[list[str]]]:
    return {number: [[candidate['name'] for candidate in item['lithology_candidates']] for item in layers]
            for number, layers in evidence.get('layer_proposals', {}).items()}


def evaluate(samples: list[tuple[TableData, TableData, dict[str, list[list[str]]]]]) -> dict:
    fields = defaultdict(Counter)
    confusion = defaultdict(Counter)
    classes = defaultdict(Counter)
    produced_classes = set()
    well_numbers = Counter()
    boundary = Counter()
    boundary_wells = []
    interval_support = interval_matches = interval_false_positives = 0
    interval_kinds = defaultdict(Counter)
    interval_wells = []

    def measure(key: str, left, right):
        expected, actual = number_text(left), number_text(right)
        substitutions, deletions, insertions = edit_counts(expected, actual)
        fields[key].update(reference=len(expected), substitutions=substitutions,
                           deletions=deletions, insertions=insertions)

    for sheet, (reference, prediction, rankings) in enumerate(samples):
        expected_numbers = Counter(well.number for well in reference.boreholes)
        predicted_numbers = Counter(well.number for well in prediction.boreholes)
        well_numbers.update(reference=len(reference.boreholes), predicted=len(prediction.boreholes),
                            matched=sum((expected_numbers & predicted_numbers).values()))
        for expected, actual in well_pairs(reference.boreholes, prediction.boreholes):
            for field in ('number', 'mouth_elevation', 'water_elevation'):
                measure(field, getattr(expected, field, None), getattr(actual, field, None))
            left_layers = expected.layers if expected else []
            right_layers = actual.layers if actual else []
            mapping = compare_boundaries(left_layers, right_layers)
            matched_predictions = set(mapping.values())
            missed = [layer.bottom_elevation for i, layer in enumerate(left_layers)
                      if layer.bottom_elevation is not None and i not in mapping]
            extra = [layer.bottom_elevation for i, layer in enumerate(right_layers)
                     if layer.bottom_elevation is not None and i not in matched_predictions]
            counts = {'reference': len(mapping) + len(missed), 'predicted': len(mapping) + len(extra), 'matched': len(mapping)}
            boundary.update(counts)
            boundary_wells.append({'sheet_index': sheet, 'reference_number': expected.number if expected else None,
                                   'predicted_number': actual.number if actual else None, **counts,
                                   'missed_elevations_m': missed, 'extra_elevations_m': extra})
            for layer in right_layers:
                if layer.description.strip():
                    produced_classes.add(normalize(layer.description))
            for i, truth in enumerate(left_layers):
                if not truth.description.strip():
                    continue
                key = normalize(truth.description)
                found = mapping.get(i)
                top = rankings.get(actual.number, []) if actual else []
                options = top[found] if found is not None and found < len(top) else []
                placed = right_layers[found].description if found is not None else ''
                if not options and placed:
                    options = [placed]
                normalized = [normalize(option) for option in options[:3] if option.strip()]
                classes[key].update(reference=1, predicted=int(bool(normalized)),
                                    top1=int(normalized[:1] == [key]), top3=int(key in normalized))
                confusion[key][normalized[0] if normalized else '(пропуск)'] += 1
            ore_matches = {}
            for kind in ('uranium_001', 'uranium_below_001'):
                left = getattr(expected, kind, None)
                right = getattr(actual, kind, None)
                has_reference = left is not None and left.top is not None and left.bottom is not None
                has_prediction = right is not None and right.top is not None and right.bottom is not None
                matched = (has_reference and has_prediction and abs(left.top - right.top) <= .5
                           and abs(left.bottom - right.bottom) <= .5)
                interval_support += has_reference
                interval_matches += matched
                interval_false_positives += has_prediction and not matched
                interval_kinds[kind].update(reference=int(has_reference), predicted=int(has_prediction), matched=int(matched))
                ore_matches[kind] = {'reference': left.model_dump() if has_reference else None,
                                     'prediction': right.model_dump() if has_prediction else None, 'matched': matched}
            interval_wells.append({'sheet_index': sheet, 'number': (expected or actual).number, **ore_matches})

    def rate(top: int, total: int) -> float | None:
        return top / total if total else None

    def character_result(counts: Counter) -> dict:
        total = counts['reference']
        errors = counts['substitutions'] + counts['deletions'] + counts['insertions']
        return {**counts, 'score': max(0, 1 - errors / total) if total else None}

    combined = Counter()
    for counts in fields.values():
        combined.update(counts)
    class_total = Counter()
    for counts in classes.values():
        class_total.update(counts)
    return {
        'characters': {**character_result(combined), 'fields': {k: character_result(v) for k, v in fields.items()}},
        'well_numbers': {**well_numbers, 'precision': rate(well_numbers['matched'], well_numbers['predicted']),
                         'recall': rate(well_numbers['matched'], well_numbers['reference'])},
        'lithology': {'reference_classes': len(classes), 'predicted_classes': len(produced_classes),
                      'checked_classes': sum(bool(c['predicted']) for c in classes.values()),
                      'coverage': rate(class_total['predicted'], class_total['reference']),
                      'top1': rate(class_total['top1'], class_total['reference']),
                      'top3': rate(class_total['top3'], class_total['reference']),
                      'by_class': dict(classes), 'confusion_matrix': dict(confusion)},
         'boundaries': {**boundary, 'tolerance_m': 0.5, 'precision': rate(boundary['matched'], boundary['predicted']),
                        'recall': rate(boundary['matched'], boundary['reference']), 'wells': boundary_wells},
        'ore': {'reference_intervals': interval_support, 'matched': interval_matches,
                'false_positives': interval_false_positives, 'tolerance_m': 0.5,
                'by_threshold': dict(interval_kinds), 'wells': interval_wells},
    }
