"""Поиск графических якорей возле связанных OCR-подписей."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .evaluation.annotation import Anchor, AnnotatedWell
from .models import Borehole


@dataclass
class Label:
    text: str
    left: int
    top: int
    right: int
    bottom: int
    blue: bool
    confidence: float

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def height(self) -> int:
        return max(1, self.bottom - self.top)


def horizontal_runs(mask: np.ndarray, y0: int, y1: int, x: float, radius: float):
    left = max(0, round(x - radius))
    right = min(mask.shape[1], round(x + radius) + 1)
    for y in range(max(0, y0), min(y1, mask.shape[0])):
        pixels = np.flatnonzero(mask[y, left:right]) + left
        for _, group in groupby(enumerate(pixels), lambda pair: pair[1] - pair[0]):
            values = [point for _, point in group]
            yield int(values[0]), int(values[-1]), y


def find_tick(mask: np.ndarray, x: float, top: int, bottom: int, unit: int, mouth: bool) -> Anchor | None:
    """Риска соединяется с осью скважины; у основания устья ось идёт вниз."""
    results = []
    stem = max(5, round(unit * .45))
    for left, right, y in horizontal_runs(mask, top, bottom, x, unit * 1.5):
        width = right - left + 1
        center = (left + right) / 2
        if not .4 * unit <= width <= 1.25 * unit or abs(center - x) > .75 * unit:
            continue
        col = round(center)
        start, stop = (y + 3, y + 3 + stem) if mouth else (y - 2 - stem, y - 2)
        if start < 0 or stop > mask.shape[0]:
            continue
        support = mask[start:stop, max(col - 2, 0):col + 3].any(axis=1).mean()
        if support < .8:
            continue
        if mouth:
            wing_y = y - max(4, round(unit * .21))
            if wing_y < 0:
                continue
            wing = mask[wing_y, left:right + 1]
            middle = width // 2
            if not (wing[:middle].any() and wing[middle + 1:].any() and not wing[middle]):
                continue
        score = support - abs(center - x) / (2 * unit) + width / (5 * unit)
        results.append((score, center, y))
    if not results:
        return None
    _, center, y = max(results)
    band = [(x, row) for _, x, row in results if abs(x - center) <= 2 and abs(row - y) <= 2]
    x = sum(x for x, _ in band) / len(band)
    center_y = sum(row for _, row in band) / len(band)
    if mouth:
        # A row of the triangle base can join the relief line and fail the width filter.
        # Look inside the base for the contiguous stripe; the narrow stem cannot fill it.
        radius = max(3, round(unit * .18))
        col = round(center)
        if radius <= col < mask.shape[1] - radius:
            core = mask[max(0, y - 2):y + 3, col - radius:col + radius + 1].all(axis=1)
            rows = np.flatnonzero(core) + max(0, y - 2)
            for _, group in groupby(enumerate(rows), lambda pair: pair[1] - pair[0]):
                stripe = [int(row) for _, row in group]
                if y in stripe:
                    center_y = sum(stripe) / len(stripe)
                    break
    return Anchor(x=x, y=center_y)


def find_triangle(mask: np.ndarray, label: Label) -> Anchor | None:
    """На бледных сканах основание треугольника может сливаться с рельефом."""
    unit = label.height
    best = None
    stop = min(mask.shape[0] - unit, label.bottom + 3 * unit)
    for y in range(label.bottom + unit // 2, stop):
        for x in range(max(unit, round(label.x - unit * .45)), min(mask.shape[1] - unit, round(label.x + unit * .45) + 1)):
            axis = mask[y + 2:y + unit, x - 1:x + 2].any(axis=1).mean()
            if axis < .75 or not mask[y, x - 2:x + 3].any():
                continue
            for height in range(round(unit * .55), round(unit * 1.05) + 1, 2):
                for half_width in range(round(unit * .17), round(unit * .35) + 1, 2):
                    hits = 0
                    for part in (.2, .4, .6, .8):
                        row = y - round(height * part)
                        if row < 0:
                            continue
                        offset = max(2, round(half_width * (1 - part)))
                        hits += int(mask[row, x - offset - 1:x - offset + 2].any())
                        hits += int(mask[row, x + offset - 1:x + offset + 2].any())
                    interior = mask[max(0, y - height + 2):y - 4, x]
                    if hits < 8 or not interior.size or interior.mean() > .35:
                        continue
                    score = axis - abs(x - label.x) / (unit * 3)
                    if best is None or score > best[0]:
                        best = (score, x, y)
    return Anchor(x=best[1], y=best[2]) if best else None


def find_inverted_triangle(mask: np.ndarray, label: Label) -> Anchor | None:
    """Приложение 59: треугольник обращён вершиной к поверхности."""
    unit = label.height
    results = []
    for left, right, top in horizontal_runs(mask, label.bottom, label.bottom + 2 * unit, label.x, unit):
        width = right - left + 1
        center = (left + right) / 2
        if not .35 * unit <= width <= unit or abs(center - label.x) > .45 * unit:
            continue
        col = round(center)
        flank = max(4, width // 2)
        if col - flank < 0 or col + flank >= mask.shape[1]:
            continue
        for height in range(max(6, round(unit * .45)), round(unit * 1.1) + 1):
            tip = top + height
            if tip + unit >= mask.shape[0]:
                break
            stem = mask[tip + 1:tip + unit, col - 1:col + 2].any(axis=1).mean()
            if stem < .8 or not mask[tip, col - 1:col + 2].any():
                continue
            surface = mask[tip - 1:tip + 2, col - flank:col + flank + 1].any(axis=0)
            if not (surface[:flank - 2].all() and surface[flank + 3:].all()):
                continue
            for part in (.25, .5, .75):
                row = top + round(height * part)
                offset = max(2, round((width - 1) / 2 * (1 - part)))
                if (not mask[row, col - offset - 1:col - offset + 2].any()
                        or not mask[row, col + offset - 1:col + offset + 2].any()
                        or mask[row, col]):
                    break
            else:
                score = stem - abs(center - label.x) / (2 * unit)
                results.append((score, center, tip, flank))
    if not results:
        return None
    _, x, tip, flank = max(results, key=lambda candidate: (candidate[0], -candidate[2]))
    col = round(x)
    surface = mask[tip - 1:tip + 2, col - flank:col + flank + 1]
    rows = np.flatnonzero(surface[:, :flank - 2].all(axis=1) & surface[:, flank + 3:].all(axis=1))
    if rows.size:
        tip += float(rows.mean()) - 1
    return Anchor(x=x, y=tip)


def refine_mouth_on_relief(surface: np.ndarray, mouth: Anchor, unit: int) -> Anchor:
    """Устье — пересечение оси с рельефом: проверяем штрих за пределами треугольника."""
    x, y = round(mouth.x), round(mouth.y)
    inner, outer = max(4, round(unit * .34)), max(8, round(unit * .65))
    if x < outer or x + outer >= surface.shape[1]:
        return mouth
    radius = max(3, round(unit * .25))
    top, bottom = max(0, y - radius), y + radius + 1
    left = surface[top:bottom, x - outer:x - inner + 1].mean(axis=1)
    right = surface[top:bottom, x + inner:x + outer + 1].mean(axis=1)
    rows = np.flatnonzero((left >= .8) & (right >= .8)) + top
    if rows.size and rows[-1] - rows[0] <= 2:
        return Anchor(x=mouth.x, y=float(rows.mean()))
    return mouth


def water_depth_fits(mouth: Anchor, bottom: Anchor, y: float, depth: float) -> bool:
    bottom_depth = float(bottom.text)
    if not (mouth.y < y < bottom.y and 0 < depth < bottom_depth):
        return False
    metres_per_pixel = bottom_depth / (bottom.y - mouth.y)
    return abs(y - mouth.y - depth / metres_per_pixel) <= max(3, 1 / metres_per_pixel)


def find_water(blue: np.ndarray, pale_blue: np.ndarray, mouth: Anchor, bottom: Anchor,
               label: Label, unit: int) -> Anchor | None:
    start = max(round(mouth.y), label.bottom)
    stop = min(round(bottom.y), label.bottom + round(unit * 1.5))
    span = max(6, unit // 3)
    slope = (bottom.x - mouth.x) / (bottom.y - mouth.y)
    bands = []
    pale_bands = []
    for y in range(start, stop):
        x = round(mouth.x + (y - mouth.y) * slope)
        segment = blue[y, max(0, x - span):x + span + 1]
        if segment.sum() >= span:
            bands.append(y)
        # A pale mark may arrive from one side and be interrupted by the dark well axis.
        if any(right - left + 1 >= span * 2 and left <= x + 2 and right >= x - 2
               for left, right, _ in horizontal_runs(pale_blue, y, y + 1, x, unit * 1.5)):
            pale_bands.append(y)
    for rows in (bands, pale_bands):
        marks = []
        for _, group in groupby(enumerate(rows), lambda pair: pair[1] - pair[0]):
            y = float(np.mean([value for _, value in group]))
            if water_depth_fits(mouth, bottom, y, float(label.text)):
                marks.append(y)
        if marks:
            if len(marks) == 1:
                y = marks[0]
                return Anchor(x=mouth.x + (y - mouth.y) * slope, y=y, text=label.text)
            return None
    return None


def find_bottom_ticks(dark: np.ndarray, faint: np.ndarray, mouth: Anchor, unit: int,
                      labels: list[Label]) -> list[tuple[float, float, Anchor, str]]:
    bottoms = []
    for label in labels:
        if (label.blue or not re.fullmatch(r'\d{1,3}(?:\.\d{1,2})?', label.text)
                or not 4 * unit < label.top - mouth.y < 78 * unit or abs(label.x - mouth.x) > 2 * unit):
            continue
        tip = find_tick(dark, label.x, label.top - round(unit * 1.15),
                        label.top - round(unit * .25), unit, mouth=False)
        if tip is None:
            tip = find_tick(faint, label.x, label.top - round(unit * 1.15),
                            label.top - round(unit * .12), unit, mouth=False)
        if tip is not None:
            bottoms.append((abs(label.x - mouth.x), abs(tip.x - mouth.x), tip, label.text))
    return bottoms


def find_anchors(dark: np.ndarray, faint: np.ndarray, medium: np.ndarray, blue: np.ndarray, pale_blue: np.ndarray,
                 mouth_label: Label, water_label: Label | None,
                 labels: list[Label], retry_depth: Callable[[Anchor, int], list[Label]] | None
                 ) -> tuple[Anchor, Anchor, Anchor | None] | None:
    unit = mouth_label.height
    mouth = find_tick(dark, mouth_label.x, mouth_label.bottom + round(unit * .45),
                      mouth_label.bottom + round(unit * 2), unit, mouth=True)
    if mouth is None:
        mouth = (find_inverted_triangle(faint, mouth_label) or find_inverted_triangle(medium, mouth_label)
                 or find_triangle(faint, mouth_label))
        if mouth is None:
            return None
        mouth = refine_mouth_on_relief(faint, mouth, unit)
    bottoms = find_bottom_ticks(dark, faint, mouth, unit, labels)
    if not bottoms and retry_depth:
        bottoms = find_bottom_ticks(dark, faint, mouth, unit, retry_depth(mouth, unit))
    if not bottoms:
        return None
    bottoms.sort(key=lambda item: item[:2])
    if len(bottoms) > 1 and bottoms[1][0] - bottoms[0][0] < unit * .35:
        return None
    _, _, bottom, depth = bottoms[0]
    mouth.text = mouth_label.text
    bottom.text = depth
    water = find_water(blue, pale_blue, mouth, bottom, water_label, unit) if water_label else None
    return mouth, bottom, water


def detect_anchors(image: np.ndarray, matches: list[tuple[Borehole, Label, Label | None]],
                   labels: list[Label], retry_depth: Callable[[Anchor, int], list[Label]] | None = None
                   ) -> list[AnnotatedWell]:
    if not matches:
        return []
    gray = image.max(axis=2)
    dark = gray < 105
    medium = gray < 150
    faint = gray < 178
    red, green, blue_channel = image.transpose(2, 0, 1)
    red = red.astype(np.int16)
    blue_delta, green_delta = blue_channel - red, green - red
    blue = (blue_delta > 35) & (green_delta > 25)
    pale_blue = (blue_delta > 22) & (green_delta > 18)
    wells = []
    for well, mouth_label, water_label in matches:
        anchors = find_anchors(dark, faint, medium, blue, pale_blue, mouth_label, water_label, labels, retry_depth)
        if anchors is not None:
            mouth, bottom, water = anchors
            wells.append(AnnotatedWell(number=well.number, mouth=mouth, bottom=bottom, water=water))
    return wells
