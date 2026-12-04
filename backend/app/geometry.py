"""Калибровка по центру основания треугольника устья и риске забоя."""

import math
import re
from typing import Literal

from pydantic import BaseModel

from .evaluation.annotation import Annotation, Point
from .models import TableData


class LayerPosition(Point):
    index: int


class WellGeometry(BaseModel):
    number: str
    mouth: Point
    bottom: Point
    water: Point | None
    mouth_elevation: float
    m_per_px: float
    water_residual_m: float | None
    rms_m: float | None
    layers: list[LayerPosition]


class PageGeometry(BaseModel):
    page: int
    width: int
    height: int
    wells: list[WellGeometry]
    source: Literal['ocr', 'manual'] = 'manual'


def annotation_from_ocr(evidence: dict, page: int) -> Annotation | None:
    if not evidence.get('anchors'):
        return None
    return Annotation.model_validate({'page': page, 'width': evidence['width'], 'height': evidence['height'],
                                      'wells': evidence['anchors']})


def calibrate(annotation: Annotation, table: TableData) -> PageGeometry:
    wells = []
    for row in table.boreholes:
        anchor = next((item for item in annotation.wells if item.number == row.number), None)
        if not anchor or not anchor.mouth or not anchor.bottom or row.mouth_elevation is None:
            continue
        mouth, bottom = anchor.mouth, anchor.bottom
        depth_text = (bottom.text or '').strip().replace(',', '.')
        if not re.fullmatch(r'\d+(?:\.\d+)?', depth_text) or bottom.y <= mouth.y:
            continue
        depth = float(depth_text)
        if not math.isfinite(depth) or depth <= 0:
            continue
        scale = depth / (bottom.y - mouth.y)
        if not math.isfinite(scale) or scale <= 0:
            continue
        residual = None
        if anchor.water and row.water_elevation is not None and mouth.y <= anchor.water.y <= bottom.y:
            residual = row.mouth_elevation - (anchor.water.y - mouth.y) * scale - row.water_elevation
        positions = []
        for index, layer in enumerate(row.layers):
            if layer.bottom_elevation is None:
                continue
            ratio = (row.mouth_elevation - layer.bottom_elevation) / depth
            if 0 <= ratio <= 1:
                positions.append(LayerPosition(index=index, x=mouth.x + ratio * (bottom.x - mouth.x),
                                               y=mouth.y + ratio * (bottom.y - mouth.y)))
        wells.append(WellGeometry(number=row.number, mouth=mouth, bottom=bottom, water=anchor.water,
                                  mouth_elevation=row.mouth_elevation, m_per_px=scale, water_residual_m=residual,
                                  rms_m=abs(residual) if residual is not None else None, layers=positions))
    return PageGeometry(page=annotation.page, width=annotation.width, height=annotation.height, wells=wells)
