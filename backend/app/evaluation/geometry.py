"""Контроль масштаба по воде и сравнение якорей в координатах растра."""

from math import hypot, sqrt

from pydantic import BaseModel, FiniteFloat, PositiveInt, model_validator

from .annotation import Annotation
from ..geometry import calibrate
from ..models import TableData

TOLERANCE_M = 0.5


class SheetDatum(BaseModel):
    """Ручной отсчёт по горизонтальной линии и линейке листа с единым масштабом."""

    width: PositiveInt
    height: PositiveInt
    y: FiniteFloat
    elevation_m: FiniteFloat
    scale_start_x: FiniteFloat
    scale_end_x: FiniteFloat
    scale_length_m: FiniteFloat

    @model_validator(mode='after')
    def check_raster(self):
        if not (0 <= self.y < self.height and 0 <= self.scale_start_x < self.scale_end_x < self.width
                and self.scale_length_m > 0):
            raise ValueError('Горизонт и концы линейки должны лежать внутри растра; длина должна быть положительной')
        return self

    @property
    def m_per_px(self) -> float:
        return self.scale_length_m / (self.scale_end_x - self.scale_start_x)

    def elevation_at(self, y: float) -> float:
        return self.elevation_m + (self.y - y) * self.m_per_px


class VerticalHorizons(BaseModel):
    width: PositiveInt
    height: PositiveInt
    upper_y: FiniteFloat
    lower_y: FiniteFloat
    upper_elevation_m: FiniteFloat
    lower_elevation_m: FiniteFloat

    @model_validator(mode='after')
    def check_raster(self):
        if not (0 <= self.upper_y < self.lower_y < self.height
                and self.lower_elevation_m < self.upper_elevation_m):
            raise ValueError('Горизонты должны лежать внутри растра и иметь убывающие отметки')
        return self

    @property
    def m_per_px(self) -> float:
        return (self.upper_elevation_m - self.lower_elevation_m) / (self.lower_y - self.upper_y)

    def elevation_at(self, y: float) -> float:
        return self.upper_elevation_m + (self.upper_y - y) * self.m_per_px


def check_geometry(reference: TableData, proposal: Annotation | None,
                   reviewed: Annotation | None = None) -> list[dict]:
    if proposal and reviewed and (proposal.page, proposal.width, proposal.height) != (reviewed.page, reviewed.width, reviewed.height):
        raise ValueError('Эталонные якоря и OCR должны относиться к одному растру')
    proposed = {well.number: well for well in proposal.wells} if proposal else {}
    checked = {well.number: well for well in calibrate(proposal, reference).wells} if proposal else {}
    reviewed_anchors = {well.number: well for well in reviewed.wells} if reviewed else {}
    reviewed_geometry = {well.number: well for well in calibrate(reviewed, reference).wells} if reviewed else {}
    rows = []
    for row in reference.boreholes:
        well = checked.get(row.number)
        anchor = proposed.get(row.number)
        manual = reviewed_anchors.get(row.number)
        manual_well = reviewed_geometry.get(row.number)
        residual = well.water_residual_m if well else None
        reference_depth = (row.mouth_elevation - row.water_elevation
                           if row.mouth_elevation is not None and row.water_elevation is not None else None)
        expected_water = well.water_table_point if well else None
        distances = {}
        if anchor and manual:
            for key in ('mouth', 'bottom', 'water'):
                left, right = getattr(anchor, key), getattr(manual, key)
                if left and right:
                    distances[key] = hypot(left.x - right.x, left.y - right.y)
        rows.append({'number': row.number,
                     'anchors': anchor.model_dump(include={'mouth', 'bottom', 'water'}) if anchor else None,
                     'reviewed_anchors': manual.model_dump(include={'mouth', 'bottom', 'water'}) if manual else None,
                     'anchor_distance_px': distances,
                     'm_per_px': well.m_per_px if well else None,
                     'water_depth_image_m': reference_depth - residual if residual is not None else None,
                     'water_depth_reference_m': reference_depth,
                     'water_depth_label': anchor.water.text if anchor and anchor.water else None,
                     'water_reference_point': expected_water.model_dump() if expected_water else None,
                     'water_vertical_offset_px': (well.water.y - expected_water.y
                                                  if expected_water and well.water and residual is not None else None),
                     'water_residual_m': residual,
                     'reviewed_water_residual_m': manual_well.water_residual_m if manual_well else None,
                     'within_tolerance': abs(residual) <= TOLERANCE_M if residual is not None else None})
    return rows


def summarize_geometry(rows: list[dict]) -> dict:
    residuals = [well['water_residual_m'] for well in rows if well['water_residual_m'] is not None]
    within_tolerance = sum(well['within_tolerance'] is True for well in rows)
    return {'tolerance_m': TOLERANCE_M, 'reference_wells': len(rows),
            'checked_wells': len(residuals), 'within_tolerance': within_tolerance,
            'acceptance_passed': bool(rows) and within_tolerance == len(rows),
            'rms_m': sqrt(sum(value ** 2 for value in residuals) / len(residuals)) if residuals else None,
            'wells': rows}


def check_sheet_datum(datum: SheetDatum, reference: TableData, reviewed: Annotation | None) -> list[dict]:
    if reviewed is None:
        return []
    if (datum.width, datum.height) != (reviewed.width, reviewed.height):
        raise ValueError('Горизонт и ручные якоря должны относиться к одному растру')
    reviewed_wells = {well.number: well for well in reviewed.wells}
    checks = []
    for row in reference.boreholes:
        well = reviewed_wells.get(row.number)
        if well is None or well.water is None:
            continue
        water = datum.elevation_at(well.water.y)
        checks.append({'number': row.number, 'water_y': well.water.y, 'water_elevation_datum_m': water,
                       'water_elevation_reference_m': row.water_elevation,
                       'datum_minus_reference_m': water - row.water_elevation if row.water_elevation is not None else None})
    return checks
