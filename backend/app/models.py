"""Pydantic-модели таблицы извлечённых данных (формат «Разрез_1.xlsx»)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

OreLegend = Literal['annex-10', 'annex-66']
MAX_LAYERS_PER_WELL = 1000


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
    layers: list[Layer] = Field(default_factory=list, max_length=MAX_LAYERS_PER_WELL)
    uranium_001: UraniumInterval = Field(default_factory=UraniumInterval)
    uranium_below_001: UraniumInterval = Field(default_factory=UraniumInterval)
    ore_legend: OreLegend | None = None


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


class Drawing(BaseModel):
    source_page: int
    area: tuple[float, float, float, float] | None = None


class ProjectInfo(BaseModel):
    """Открытый проект (загруженное изображение + таблица)."""

    id: str
    file_name: str
    image_url: str
    page_count: int = 1
    demo: bool = False
    pdf: bool = False
    drawings: list[Drawing] = Field(default_factory=list)
    ore_legend: OreLegend | None = None
    extracted_pages: list[int] = Field(default_factory=list)
    table: TableData = Field(default_factory=TableData)


class ProjectState(ProjectInfo):
    drawing_tables: dict[int, TableData] | None = None

    def table_for(self, drawing: int) -> TableData:
        if drawing == 1:
            return self.table
        return (self.drawing_tables or {}).get(drawing, TableData())

    def set_table(self, drawing: int, table: TableData) -> None:
        if drawing == 1:
            self.table = table
        else:
            if self.drawing_tables is None:
                self.drawing_tables = {}
            self.drawing_tables[drawing] = table
