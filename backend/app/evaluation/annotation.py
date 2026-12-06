"""Версионированная разметка листа в пикселях показанного растра."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..models import MAX_LAYERS_PER_WELL, TableData


class Point(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    x: float = Field(ge=0)
    y: float = Field(ge=0)


class Anchor(Point):
    text: str | None = Field(default=None, max_length=64)


class Boundary(Point):
    lithology: str = Field(default="", max_length=1000)
    elevation: float | None = None


class TableLayerPoint(Point):
    elevation: float


class OreAnnotation(BaseModel):
    category: Literal['below_001', 'at_least_001']
    top: Point
    bottom: Point


class AnnotatedWell(BaseModel):
    number: str = Field(min_length=1, max_length=64)
    mouth: Anchor | None = None
    bottom: Anchor | None = None
    water: Anchor | None = None
    layers: list[Boundary] = Field(default_factory=list, max_length=MAX_LAYERS_PER_WELL)
    layer_points: dict[int, Boundary] = Field(default_factory=dict, max_length=MAX_LAYERS_PER_WELL)
    table_layers: dict[int, TableLayerPoint] = Field(default_factory=dict, max_length=MAX_LAYERS_PER_WELL)
    ore: list[OreAnnotation] = Field(default_factory=list, max_length=36)


class Annotation(BaseModel):
    schema_version: Literal[1] = 1
    page: int = Field(ge=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    wells: list[AnnotatedWell] = Field(default_factory=list, max_length=1000)
    reference: TableData | None = None

    @model_validator(mode='after')
    def validate_points(self) -> Self:
        numbers = set()
        for well in self.wells:
            if well.number in numbers:
                raise ValueError('Номер скважины повторяется')
            numbers.add(well.number)
            if any(not 0 <= index < MAX_LAYERS_PER_WELL for index in (*well.table_layers, *well.layer_points)):
                raise ValueError('Неверный номер слоя таблицы')
            points = [well.mouth, well.bottom, well.water, *well.layers, *well.layer_points.values(), *well.table_layers.values()]
            for interval in well.ore:
                if interval.top.y > interval.bottom.y:
                    raise ValueError('Нижняя граница интервала должна быть ниже верхней')
                points.extend((interval.top, interval.bottom))
            if any(point and (point.x >= self.width or point.y >= self.height) for point in points):
                raise ValueError('Точка выходит за границы изображения')
        return self
