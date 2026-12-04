"""Поиск графических якорей возле связанных OCR-подписей."""

import re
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
    return Anchor(x=sum(x for x, _ in band) / len(band), y=sum(row for _, row in band) / len(band))


def find_anchors(dark: np.ndarray, blue: np.ndarray, mouth_label: Label, water_label: Label | None,
                 labels: list[Label]) -> tuple[Anchor, Anchor, Anchor | None] | None:
    unit = mouth_label.height
    mouth = find_tick(dark, mouth_label.x, mouth_label.bottom + round(unit * .45),
                      mouth_label.bottom + round(unit * 2), unit, mouth=True)
    if mouth is None:
        return None
    bottoms = []
    for label in labels:
        if (label.blue or not re.fullmatch(r'\d{1,3}(?:\.\d{1,2})?', label.text)
                or not 4 * unit < label.top - mouth.y < 55 * unit or abs(label.x - mouth.x) > 2 * unit):
            continue
        tip = find_tick(dark, label.x, label.top - round(unit * 1.15),
                        label.top - round(unit * .25), unit, mouth=False)
        if tip is not None:
            bottoms.append((abs(label.x - mouth.x), abs(tip.x - mouth.x), tip, label.text))
    if not bottoms:
        return None
    bottoms.sort(key=lambda item: item[:2])
    if len(bottoms) > 1 and bottoms[1][0] - bottoms[0][0] < unit * .35:
        return None
    _, _, bottom, depth = bottoms[0]
    mouth.text = mouth_label.text
    bottom.text = depth
    water = None
    if water_label is not None:
        bands = []
        for y in range(max(round(mouth.y), water_label.bottom),
                       min(round(bottom.y), water_label.bottom + round(unit * 1.5))):
            ratio = (y - mouth.y) / (bottom.y - mouth.y)
            x = round(mouth.x + ratio * (bottom.x - mouth.x))
            span = max(6, unit // 3)
            segment = blue[y, max(0, x - span):x + span + 1]
            if segment.sum() >= span:
                bands.append(y)
        runs = [list(group) for _, group in groupby(enumerate(bands), lambda pair: pair[1] - pair[0])]
        if len(runs) == 1:
            y = sum(value for _, value in runs[0]) / len(runs[0])
            x = mouth.x + (y - mouth.y) / (bottom.y - mouth.y) * (bottom.x - mouth.x)
            water = Anchor(x=x, y=y, text=water_label.text)
    return mouth, bottom, water


def detect_anchors(image: np.ndarray, matches: list[tuple[Borehole, Label, Label | None]],
                   labels: list[Label]) -> list[AnnotatedWell]:
    if not matches:
        return []
    dark = image.max(axis=2) < 105
    red, green, blue_channel = image.transpose(2, 0, 1)
    red = red.astype(np.int16)
    blue = (blue_channel - red > 35) & (green - red > 25)
    wells = []
    for well, mouth_label, water_label in matches:
        anchors = find_anchors(dark, blue, mouth_label, water_label, labels)
        if anchors is not None:
            mouth, bottom, water = anchors
            wells.append(AnnotatedWell(number=well.number, mouth=mouth, bottom=bottom, water=water))
    return wells
