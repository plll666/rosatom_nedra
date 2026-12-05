"""Калибровка по центру основания треугольника устья и риске забоя."""

import math
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from .evaluation.annotation import Annotation, Point
from .models import TableData


@dataclass(frozen=True)
class WellAxis:
    mouth: Point
    bottom: Point
    mouth_elevation: float
    m_per_px: float

    def elevation_at(self, y: float) -> float | None:
        if self.mouth.y <= y <= self.bottom.y:
            return self.mouth_elevation - (y - self.mouth.y) * self.m_per_px
        return None

    def point_at(self, elevation: float) -> Point | None:
        height = self.bottom.y - self.mouth.y
        bottom_elevation = self.mouth_elevation - height * self.m_per_px
        if not bottom_elevation <= elevation <= self.mouth_elevation:
            return None
        ratio = min(1.0, (self.mouth_elevation - elevation) / (height * self.m_per_px))
        return Point(x=self.mouth.x + ratio * (self.bottom.x - self.mouth.x),
                     y=self.mouth.y + ratio * height)


class LayerPosition(Point):
    index: int


class LithologySuggestion(BaseModel):
    index: int
    names: list[str]
    automatically_filled: bool = False


class WellGeometry(BaseModel):
    number: str
    mouth: Point
    bottom: Point
    water: Point | None
    water_table_point: Point | None = None
    mouth_elevation: float
    bottom_depth_m: float
    m_per_px: float
    water_residual_m: float | None
    rms_m: float | None
    layers: list[LayerPosition]

class PageGeometry(BaseModel):
    page: int
    width: int
    height: int
    wells: list[WellGeometry]
    manual_layers: dict[str, list[LayerPosition]] = Field(default_factory=dict)
    lithology_suggestions: dict[str, list[LithologySuggestion]] = Field(default_factory=dict)
    source: Literal['ocr', 'manual'] = 'manual'


def annotation_from_ocr(evidence: dict, page: int) -> Annotation | None:
    if not evidence.get('anchors'):
        return None
    return Annotation.model_validate({'page': page, 'width': evidence['width'], 'height': evidence['height'],
                                      'wells': evidence['anchors']})


def calibrate(annotation: Annotation, table: TableData) -> PageGeometry:
    wells = []
    manual_layers = {}
    annotations = {well.number: well for well in annotation.wells}
    for row in table.boreholes:
        anchor = annotations.get(row.number)
        if not anchor:
            continue
        if anchor.table_layers:
            manual_layers[row.number] = [LayerPosition(index=index, x=point.x, y=point.y)
                                         for index, point in anchor.table_layers.items()
                                         if index < len(row.layers) and row.layers[index].bottom_elevation == point.elevation]
        if not anchor.mouth or not anchor.bottom or row.mouth_elevation is None:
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
        axis = WellAxis(mouth, bottom, row.mouth_elevation, scale)
        observed_water = axis.elevation_at(anchor.water.y) if anchor.water else None
        water_table_point = axis.point_at(row.water_elevation) if row.water_elevation is not None else None
        residual = (observed_water - row.water_elevation
                    if observed_water is not None and row.water_elevation is not None else None)
        positions = []
        for index, layer in enumerate(row.layers):
            if layer.bottom_elevation is None:
                continue
            point = axis.point_at(layer.bottom_elevation)
            if point is not None:
                positions.append(LayerPosition(index=index, x=point.x, y=point.y))
        wells.append(WellGeometry(number=row.number, mouth=mouth, bottom=bottom, water=anchor.water,
                                   water_table_point=water_table_point,
                                   mouth_elevation=row.mouth_elevation, bottom_depth_m=depth,
                                   m_per_px=scale, water_residual_m=residual,
                                  rms_m=abs(residual) if residual is not None else None, layers=positions))
    return PageGeometry(page=annotation.page, width=annotation.width, height=annotation.height, wells=wells, manual_layers=manual_layers)
