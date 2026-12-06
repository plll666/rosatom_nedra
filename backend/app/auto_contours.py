"""Предложения по замкнутым заполненным контурам внутри профиля скважин."""

from collections.abc import Iterator, Sequence
from hashlib import sha256

import cv2
import numpy as np

from .evaluation.annotation import AnnotatedWell, Point
from .geometry import AutoTrace


def detect_auto_traces(image: np.ndarray, wells: Sequence[AnnotatedWell],
                       label_boxes: Sequence[Sequence[int]] = ()) -> list[AutoTrace]:
    """Ищет форму линзы по тёмной обводке или по границе цветной заливки."""
    height, width = image.shape[:2]
    axes = sorted(
        ((well.mouth, well.bottom) for well in wells
         if well.mouth and well.bottom and well.mouth.y < well.bottom.y
         and all(point.x < width and point.y < height for point in (well.mouth, well.bottom))),
        key=lambda axis: axis[0].x,
    )
    if len(axes) < 2:
        return []
    if any(a.x >= b.x or c.x >= d.x for (a, c), (b, d) in zip(axes, axes[1:])):
        return []
    boundary = [mouth for mouth, _ in axes] + [bottom for _, bottom in reversed(axes)]
    polygon = np.rint([(point.x, point.y) for point in boundary]).astype(np.int32)
    left, top, region_width, region_height = cv2.boundingRect(polygon)
    crop = image[top:top + region_height, left:left + region_width]
    if min(crop.shape[:2]) < 24:
        return []
    origin = np.array([left, top], dtype=np.int32)
    region = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(region, [polygon - origin], 1)

    text = np.zeros_like(region)
    for x0, y0, x1, y1 in label_boxes:
        x0, y0 = max(0, x0 - left - 2), max(0, y0 - top - 2)
        x1, y1 = min(crop.shape[1], x1 - left + 2), min(crop.shape[0], y1 - top + 2)
        if x1 > x0 and y1 > y0:
            text[y0:y1, x0:x1] = 1

    ink = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), 0, 150)
    min_span = max(24, round(crop.shape[1] * .012))
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    traces: list[tuple[tuple[int, int, int, int], AutoTrace]] = []
    for contour, color_mask in contour_candidates(crop, ink):
        x, y, span, rise = cv2.boundingRect(contour)
        if span < min_span or rise < 7 or rise > .55 * span:
            continue
        area = cv2.contourArea(contour)
        if area < .16 * span * rise or area < .90 * cv2.contourArea(cv2.convexHull(contour)):
            continue
        pad = 9
        if x < pad or y < pad or x + span + pad > crop.shape[1] or y + rise + pad > crop.shape[0]:
            continue
        rows = slice(y - pad, y + rise + pad)
        cols = slice(x - pad, x + span + pad)
        shape = np.zeros((rise + 2 * pad, span + 2 * pad), dtype=np.uint8)
        offset = np.array([x - pad, y - pad], dtype=np.int32)
        cv2.fillPoly(shape, [contour - offset], 1)
        if color_mask is not None and np.count_nonzero(shape & color_mask[rows, cols]) < .80 * shape.sum():
            continue
        if not supported_fill(lab[rows, cols], ink[rows, cols], shape, region[rows, cols], text[rows, cols],
                              color_boundary=color_mask is not None):
            continue
        trace = trace_boundaries(shape[:, pad:pad + span], left + x, top + y - pad)
        bounds = (x, y, x + span, y + rise)
        if trace is not None and (color_mask is None or not any(same_region(bounds, saved) for saved, _ in traces)):
            traces.append((bounds, trace))
    return sorted((trace for _, trace in traces), key=lambda trace: (trace.roof[0].x, trace.roof[0].y, trace.id))


def contour_candidates(crop: np.ndarray, ink: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    # Полость в тёмной обводке должна существовать без соединения разрывов.
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for contour, (_, _, _, parent) in zip(contours, hierarchy[0]):
            if parent != -1:
                yield contour, None

    # Перекрывающиеся интервалы оттенков сохраняют заливку на границах интервалов.
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    kernel = np.ones((3, 7), dtype=np.uint8)
    for start in range(0, 180, 15):
        end = start + 29
        mask = cv2.inRange(hsv, (start, 28, 160), (min(end, 179), 255, 255))
        if end >= 180:
            mask |= cv2.inRange(hsv, (0, 28, 160), (end - 180, 255, 255))
        # Соединяем лишь узкие просветы, оставленные осью скважины и штрихами.
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            yield contour, mask


def same_region(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    combined = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap >= .80 * combined


def supported_fill(lab: np.ndarray, ink: np.ndarray, shape: np.ndarray,
                   region: np.ndarray, text: np.ndarray, *, color_boundary: bool) -> bool:
    # Оцениваем заливку по ядру, окружение — за пределами самой обводки.
    near = cv2.dilate(shape, np.ones((5, 5), dtype=np.uint8))
    around = cv2.dilate(shape, np.ones((17, 17), dtype=np.uint8))
    if np.any((around != 0) & (region == 0)) or np.any((near != 0) & (text != 0)):
        return False
    core = cv2.erode(shape, np.ones((5, 5), dtype=np.uint8)) != 0
    exterior = (around != 0) & (near == 0)
    inside_clear = lab[core & (ink == 0)]
    if len(inside_clear) < 24:
        return False
    inside_color = np.median(inside_clear, axis=0)
    inside_support = np.count_nonzero(np.max(np.abs(inside_clear - inside_color), axis=1) <= 11) / core.sum()
    if inside_support < .75:
        return False
    if color_boundary:
        # Окружение может состоять из разных слоёв. Проверяем контраст с обеих сторон.
        # Середина определяется отдельно для каждого столбца, в том числе у наклонной линзы.
        center = (shape.argmax(axis=0) + shape.shape[0] - 1 - shape[::-1].argmax(axis=0)) / 2
        upper = np.arange(shape.shape[0])[:, None] < center
        for side in (upper, ~upper):
            side_pixels = exterior & side
            clear_pixels = lab[side_pixels & (ink == 0)]
            difference = np.max(np.abs(clear_pixels - inside_color), axis=1)
            if not side_pixels.any() or np.count_nonzero(difference >= 14) < .75 * side_pixels.sum():
                return False
        return True

    outside_clear = lab[exterior & (ink == 0)]
    if not len(outside_clear):
        return False
    outside_color = np.median(outside_clear, axis=0)
    if np.max(np.abs(inside_color - outside_color)) < 14:
        return False
    outside_support = np.count_nonzero(np.max(np.abs(outside_clear - outside_color), axis=1) <= 11) / exterior.sum()
    return outside_support >= .65


def trace_boundaries(shape: np.ndarray, x0: int, y0: int) -> AutoTrace | None:
    span = shape.shape[1]
    roof_y = shape.argmax(axis=0)
    base_y = shape.shape[0] - 1 - shape[::-1].argmax(axis=0)
    thickness = base_y - roof_y + 1
    if np.any(shape.sum(axis=0) != thickness):
        return None
    peak = thickness.max()
    if not max(7, .045 * span) <= peak <= .34 * span:
        return None
    # Узкие концы, заполненная середина и изгиб обеих границ относительно хорды.
    tip_band = max(2, round(.08 * span))
    if max(thickness[:tip_band].max(), thickness[-tip_band:].max()) > .68 * peak:
        return None
    if np.median(thickness[span // 3:2 * span // 3]) < .75 * peak:
        return None
    middle_y = (roof_y + base_y) / 2
    chord = np.linspace(middle_y[0], middle_y[-1], span)
    if abs(chord[-1] - chord[0]) > .28 * span:
        return None
    if min(np.max(chord - roof_y), np.max(base_y - chord)) < .18 * peak:
        return None

    xs = np.linspace(0, span - 1, min(span, 33)).round().astype(int)
    if np.any(thickness[xs[1:-1]] <= 1):
        return None
    roof = [Point(x=x0 + int(x), y=y0 + int(roof_y[x])) for x in xs]
    base = [Point(x=x0 + int(x), y=y0 + int(base_y[x])) for x in xs]
    for index in (0, -1):
        tip = Point(x=roof[index].x, y=(roof[index].y + base[index].y) / 2)
        roof[index] = base[index] = tip
    points = tuple((point.x, point.y) for point in roof + base)
    identifier = sha256(repr(points).encode('ascii')).hexdigest()[:20]
    return AutoTrace(id=f'auto-contour-{identifier}', roof=roof, base=base)
