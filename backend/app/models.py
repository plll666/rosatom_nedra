"""Pydantic-модели таблицы извлечённых данных (формат «Разрез_1.xlsx»)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

OreLegend = Literal['annex-10', 'annex-66']


class UraniumInterval(BaseModel):
    """Границы уранового оруднения (нижняя и верхняя), м."""

    model_config = ConfigDict(allow_inf_nan=False)
    bottom: Optional[float] = None
    top: Optional[float] = None


class Layer(BaseModel):
    """Слой: абсолютная отметка подошвы и литологическое описание."""

    model_config = ConfigDict(allow_inf_nan=False)
    bottom_elevation: Optional[float] = None
    description: str = Field(default="", max_length=1000)


class Borehole(BaseModel):
    """Скважина: номер, устье, уровень воды, слои и интервал оруднения."""

    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)
    number: str = Field(min_length=1, max_length=64)
    mouth_elevation: Optional[float] = None
    water_elevation: Optional[float] = None
    layers: list[Layer] = Field(default_factory=list, max_length=18)
    uranium_001: UraniumInterval = Field(default_factory=UraniumInterval)
    uranium_below_001: UraniumInterval = Field(default_factory=UraniumInterval)


class TableData(BaseModel):
    """Таблица по всем скважинам разреза."""

    boreholes: list[Borehole] = Field(default_factory=list, max_length=1000)


class LogEntry(BaseModel):
    """Запись журнала обработки."""

    time: str
    level: str = "info"
    text: str


class ProcessResult(BaseModel):
    table: TableData
    logs: list[LogEntry] = Field(default_factory=list)


class ProjectInfo(BaseModel):
    """Открытый проект (загруженное изображение + таблица)."""

    id: str
    file_name: str
    image_url: str
    page_count: int = 1
    demo: bool = False
    ore_legend: OreLegend | None = None
    extracted_pages: list[int] = Field(default_factory=list)
    table: TableData = Field(default_factory=TableData)
