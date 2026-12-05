"""Предложения слоёв по сплошным контактам и образцам штриховки из легенд."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .evaluation.annotation import AnnotatedWell
from .geometry import WellAxis
from .legend import SOURCES, TEMPLATE_SOURCES, lithologies
from .models import Borehole


def ink(image: np.ndarray, threshold: int = 222) -> np.ndarray:
    low, high = image.min(axis=2), image.max(axis=2)
    return ((high < threshold) & (high - low < 42)).astype(np.uint8)


def horizontal_grid_rows(image: np.ndarray, leftmost_well: float, rightmost_well: float) -> np.ndarray:
    """Длинная горизонталь, продолжающаяся в поле листа за группой скважин."""
    span = rightmost_well - leftmost_well
    if span < image.shape[1] * .22:
        return np.array([], dtype=int)
    start = max(0, round(leftmost_well - .13 * span))
    stop = min(image.shape[1], round(rightmost_well + .08 * span))
    flank = max(1, round(leftmost_well) - start)
    dark = ink(image[:, start:stop:3])
    return np.flatnonzero((dark.mean(axis=1) > .84) & (dark[:, :(flank + 2) // 3].mean(axis=1) > .84))


def well_strip(image: np.ndarray, well: AnnotatedWell, radius: int) -> tuple[np.ndarray, int]:
    mouth, bottom = well.mouth, well.bottom
    top = round(mouth.y)
    rows = np.arange(top, round(bottom.y) + 1, dtype=np.float32)
    axis = mouth.x + (rows - mouth.y) * (bottom.x - mouth.x) / (bottom.y - mouth.y)
    x = axis[:, None] + np.arange(-radius, radius + 1, dtype=np.float32)
    y = np.broadcast_to(rows[:, None], x.shape).copy()
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(255, 255, 255)), top


def find_contacts(mask: np.ndarray, unit: int, axis: int, *, extended: bool = False) -> list[tuple[float, float]]:
    """Собираем линии на флангах, исключая тёмный ствол и его толщину."""
    arms = []
    gap = max(3, round(.20 * unit))
    if extended:
        # Более длинный штрих можно проследить и через разрыв у оси или каротажной кривой.
        flanks = ((0, axis - round(.18 * unit), -1), (axis + round(.36 * unit), mask.shape[1] - 1, 1))
        angle_step, threshold, minimum_length = np.pi / 360, max(5, round(unit * .7)), unit
        minimum_spans, maximum_slope, maximum_gap = (1.4, 1.8), .65, 1.4 * unit
        line_gap = max(2, round(unit * .14))
    else:
        flanks = ((0, axis - gap, -1), (axis + gap + 1, mask.shape[1], 1))
        angle_step, threshold, minimum_length = np.pi / 180, max(10, round(unit * .75)), max(11, round(unit * .85))
        minimum_spans, maximum_slope, maximum_gap = (.8, .8), .85, max(gap + 2, .8 * unit)
        line_gap = max(2, unit // 7)
    for (left, right, side), minimum_span in zip(flanks, minimum_spans):
        flank = mask[:, left:right].copy()
        lines = cv2.HoughLinesP(flank, 1, angle_step, threshold=threshold, minLineLength=minimum_length,
                                 maxLineGap=line_gap)
        for x0, y0, x1, y1 in lines.reshape(-1, 4) if lines is not None else []:
            dx = int(x1) - int(x0)
            if abs(dx) < minimum_span * unit or abs(y1 - y0) > maximum_slope * abs(dx):
                continue
            if min(abs(x0 + left - axis), abs(x1 + left - axis)) > maximum_gap:
                continue
            y_at_axis = y0 + (y1 - y0) * (axis - x0 - left) / dx
            if .45 * unit < y_at_axis < len(mask) - .35 * unit:
                arms.append((float(y_at_axis), side, abs(dx) / unit))

    if extended:
        return [(y, length) for y, _, length in arms]

    clusters = []
    for y, side, length in sorted(arms):
        if not clusters or y - clusters[-1][0][0] > max(2, unit * .13):
            clusters.append([])
        clusters[-1].append((y, side, length))
    proposals = []
    for cluster in clusters:
        left = max((length for _, side, length in cluster if side == -1), default=0)
        right = max((length for _, side, length in cluster if side == 1), default=0)
        if not ((left and right) or left >= 1.4):
            continue
        y = float(np.average([item[0] for item in cluster], weights=[item[2] for item in cluster]))
        proposals.append((y, left + right))
    return proposals


def near_axis_contacts(mask: np.ndarray, unit: int, axis: int) -> list[tuple[float, float]]:
    """Проверяем короткие/бледные контакты, которые преобразование Хафа могло пропустить."""
    distances = np.arange(max(2, round(.23 * unit)), max(6, round(2 * unit)))
    rows = np.arange(mask.shape[0])[:, None]
    near_width = max(2, round(unit * .42))
    mid_width = max(3, round(unit * .95))
    # Допуск на неровность линии — по одному пикселю по обе стороны луча.
    vertical_kernel = np.ones((3, 1), np.uint8)
    flanks = [cv2.dilate(mask[:, axis + side * distances], vertical_kernel) for side in (-1, 1)]
    short_support = np.zeros((2, len(mask)))
    long_left = np.zeros(len(mask))
    for slope in np.linspace(-1, 1, 33):
        sample = np.clip(rows + np.rint(slope * distances).astype(int), 0, len(mask) - 1)
        for side, flank in enumerate(flanks):
            values = np.take_along_axis(flank, sample, axis=0)
            start = values[:, :near_width].mean(axis=1)
            short_support[side] = np.maximum(short_support[side], np.minimum(start, values[:, :mid_width].mean(axis=1)))
            if side == 0:
                long_left = np.maximum(long_left, np.minimum(start, values.mean(axis=1)))
    # Слабый одиночный штрих не годится: в этом случае требуем длинную линию на стороне штриховки.
    score = np.maximum(short_support.min(axis=0), long_left)
    valid = np.flatnonzero((score >= .96) & (rows[:, 0] > .45 * unit) & (rows[:, 0] < len(mask) - .35 * unit))
    # Одна линия даёт несколько соседних максимумов, возвращаем центр лучшего плато.
    groups = np.split(valid, np.where(np.diff(valid) > 1)[0] + 1)
    contacts = []
    for group in groups:
        if group.size:
            peak = score[group].max()
            center = float(np.median(group[score[group] == peak]))
            contacts.append((center, float(peak)))
    return contacts


def interrupted_contacts(mask: np.ndarray, unit: int, axis: int) -> list[tuple[float, float]]:
    """Ищем отдельные штрихи, лежащие на общей линии по обе стороны скважины."""
    if unit < 8:
        return []
    distances = np.arange(round(.25 * unit), 4 * unit)
    rows = np.arange(len(mask))[:, None]
    windows = [slice(round(start * unit), round(stop * unit))
               for start, stop in ((0, .62), (.62, 1.25), (1.25, 2), (2, 3), (3, 3.7))]
    kernel = np.ones((3, 1), np.uint8)
    flanks = [cv2.dilate(mask[:, axis + side * distances], kernel) for side in (-1, 1)]
    best = np.zeros(len(mask))
    for slope in np.linspace(-.84, .84, 49):
        shift = np.rint(slope * distances).astype(int)
        supports = []
        for side, flank in zip((-1, 1), flanks):
            y = np.clip(rows + side * shift, 0, len(mask) - 1)
            samples = np.take_along_axis(flank, y, axis=0)
            supports.append([samples[:, window].mean(axis=1) for window in windows])
        near, middle, *far = np.asarray(supports).transpose(1, 0, 2)
        distal = np.maximum.reduce(far)
        # Одного ряда штриховки мало: проверяем поддержку встречного луча с тем же углом.
        opposite = (near + middle)[::-1] / 2
        supported = (near >= .9) & (middle >= .34) & (distal >= .7) & (opposite >= .35)
        strength = .42 * near + .34 * middle + .24 * distal
        best = np.maximum(best, np.where(supported, strength, 0).max(axis=0))

    valid = np.flatnonzero((best > 0) & (rows[:, 0] > .45 * unit) & (rows[:, 0] < len(mask) - .35 * unit))
    groups = np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
    peaks = [int(group[best[group].argmax()]) for group in groups if group.size]
    return [(float(y), float(best[y])) for y in peaks]


def glyphs(mask: np.ndarray) -> np.ndarray:
    """Компоненты штриховки, нормированные по размеру, с сохранением формы."""
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    features = []
    height, width = mask.shape
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 2 or x == 0 or y == 0 or x + w == width or y + h == height or max(w, h) > 65:
            continue
        if w <= 4 and h <= 4:
            w, h = 1, 1
            component = np.ones((1, 1), dtype=np.uint8)
        else:
            component = (components[y:y + h, x:x + w] == i).astype(np.uint8)
        scale = 14 / max(w, h)
        target_w, target_h = max(1, round(w * scale)), max(1, round(h * scale))
        target = cv2.resize(component.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((18, 18), dtype=np.float32)
        x0, y0 = (18 - target_w) // 2, (18 - target_h) // 2
        canvas[y0:y0 + target_h, x0:x0 + target_w] = target
        feature = cv2.GaussianBlur(canvas, (5, 5), .9).flatten()
        magnitude = np.linalg.norm(feature)
        if not magnitude:
            continue
        feature /= magnitude
        features.append(np.append(feature, .6 if w == h == 1 else 0))
    return np.asarray(features, dtype=np.float32)


class RockTemplates:
    def __init__(self, samples: list[tuple[str, np.ndarray]] | None = None) -> None:
        if samples is not None:
            self.samples = samples
            return
        folder = Path(__file__).with_name('legend_images')
        images = {}
        for name in TEMPLATE_SOURCES:
            with Image.open(folder / f'{name}.png') as image:
                images[name] = np.asarray(image.convert('RGB'))
        self.samples = []
        for rock in lithologies():
            for source, sample in rock['samples'].items():
                if source not in images or 'variant' in sample:
                    continue  # Пронумерованные образцы не разделены на чистые фрагменты.
                left, top, right, bottom = sample['bbox']
                x, y, *_ = SOURCES[source]['crop']
                patch = images[source][(top - y) * 2 + 4:(bottom - y) * 2 - 5,
                                       (left - x) * 2 + 6:(right - x) * 2 - 6]
                descriptors = glyphs(ink(patch))
                if len(descriptors):
                    self.samples.append((rock['title'], descriptors))

    def rank(self, patch: np.ndarray) -> list[dict]:
        query = glyphs(ink(patch))
        if len(query) < 2:
            return []
        scores = {}
        for name, sample in self.samples:
            distances = np.maximum(0, (query ** 2).sum(axis=1)[:, None] +
                                   (sample ** 2).sum(axis=1) - 2 * query @ sample.T)
            distance = float(.7 * distances.min(axis=1).mean() + .3 * distances.min(axis=0).mean())
            scores[name] = min(scores.get(name, float('inf')), distance)
        return [{'name': name, 'distance': round(distance, 4)}
                for name, distance in sorted(scores.items(), key=lambda item: item[1])[:3]]

    def classify(self, band: np.ndarray, axis: int, unit: int) -> tuple[str, list[dict], int]:
        """Автозаполнение требует независимых совпадений; одиночный символ остаётся подсказкой."""
        if band.shape[0] < 12:
            return '', [], 0
        windows = ((-11, -6), (-6, -1.1), (2.2, 7.1), (7.1, 12))
        rankings = [self.rank(band[:, axis + round(left * unit):axis + round(right * unit)]) for left, right in windows]
        hits = {}
        candidates = {}
        for index, ranking in enumerate(rankings):
            for candidate in ranking:
                name, distance = candidate['name'], candidate['distance']
                candidates.setdefault(name, []).append(distance)
            if len(ranking) < 2:
                continue
            name, distance = ranking[0]['name'], ranking[0]['distance']
            margin = ranking[1]['distance'] - distance
            if (distance <= .09 and margin >= .085) or (distance <= .025 and margin >= .035) or (distance <= .012 and margin >= .02):
                hits.setdefault(name, []).append((index, margin))

        accepted = [name for name, support in hits.items()
                    if len(support) == len(windows) or sum(margin >= .035 for _, margin in support) >= 3
                    or {index // 2 for index, margin in support if margin >= .085} == {0, 1}]
        description = accepted[0] if len(accepted) == len(hits) == 1 else ''
        if description and band.shape[0] >= 3 * unit:
            height = round(band.shape[0] * .40)
            for rows in (band[:height], band[-height:]):
                for left, right in ((-11, -1.1), (2.2, 12)):
                    check = self.rank(rows[:, axis + round(left * unit):axis + round(right * unit)])
                    if (len(check) >= 2 and check[0]['name'] != description and check[0]['distance'] <= .09
                            and check[1]['distance'] - check[0]['distance'] >= .085):
                        description = ''
                        break
                if not description:
                    break
        ranking = [{'name': name, 'distance': round(float(np.median(distances)), 4)}
                   for name, distances in candidates.items()]
        ranking.sort(key=lambda item: (item['name'] != description, -len(hits.get(item['name'], [])),
                                       -len(candidates[item['name']]), item['distance']))
        return description, ranking[:3], len(hits.get(description, []))


def suggest_layers(image: np.ndarray, row: Borehole, well: AnnotatedWell, unit: int,
                   templates: RockTemplates, grid_rows: np.ndarray) -> list[dict]:
    if not well.mouth or not well.bottom or row.mouth_elevation is None or not well.bottom.text:
        return []
    span = well.bottom.y - well.mouth.y
    depth = float(well.bottom.text.replace(',', '.'))
    if span <= 0 or unit <= 0 or not np.isfinite(depth) or depth <= 0:
        return []
    axis = WellAxis(well.mouth, well.bottom, row.mouth_elevation, depth / span)
    radius = max(96, 12 * unit)
    strip, top = well_strip(image, well, radius)
    reach = min(radius, max(48, round(unit * 3.4)))
    flanks = strip[:, radius - reach:radius + reach + 1]
    lines = find_contacts(ink(flanks), unit, reach)
    short = near_axis_contacts(ink(flanks, threshold=235), unit, reach)
    wide_reach = 6 * unit
    wide_flanks = strip[:, radius - wide_reach:radius + wide_reach + 1]
    extended = find_contacts(ink(wide_flanks), unit, wide_reach, extended=True)
    interrupted = interrupted_contacts(ink(wide_flanks, threshold=235), unit, wide_reach)
    contacts = []
    for source, proposals, gap in (('contact', lines, max(3, .15 * unit)),
                                  ('near_axis_contact', short, max(4, .17 * unit)),
                                  ('extended_contact', extended, 3),
                                  ('interrupted_contact', interrupted, 3)):
        for y, score in sorted(proposals, key=lambda item: (item[1], item[0]), reverse=True):
            y += top
            if np.any(np.abs(grid_rows - y) <= 2) or any(abs(y - other[0]) <= gap for other in contacts):
                continue
            contacts.append((y, score, source))
            if len(contacts) == 18:
                break
        if len(contacts) == 18:
            break
    suggestions = []
    upper = well.mouth.y
    for y, support, source in sorted(contacts):
        # Отступ исключает линии подошвы и кровли, сохраняя мелкую штриховку тонких слоёв.
        inset = max(1, min(6, round((y - upper) * .055)))
        start, end = round(upper - top) + inset, max(0, round(y - top) - inset)
        description, ranked, supporting_windows = templates.classify(strip[start:end], radius, unit)
        elevation = axis.elevation_at(y)
        if elevation is not None:
            point = axis.point_at(elevation)
            elevation = round(elevation, 3)
            suggestions.append({'point': point.model_dump(), 'elevation': elevation,
                                'top_elevation': suggestions[-1]['elevation'] if suggestions else row.mouth_elevation,
                                'source': source, 'line_support': support, 'lithology_candidates': ranked,
                                'description': description, 'lithology_supporting_windows': supporting_windows})
        upper = y
    return suggestions
