"""Экспорт таблицы в .XLSX по формату примера «Разрез_1.xlsx»."""
from __future__ import annotations

import io
import re

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .models import Borehole, Layer, TableData, UraniumInterval

MAX_LAYER_PAIRS = 18  # как в примере: столбцы D–AM

HEADER_FILL = PatternFill("solid", fgColor="003A70")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
CELL_FONT = Font(name="Arial", size=10)
THIN = Side(style="thin", color="B8C4D4")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)


def read_workbook(source) -> TableData:
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        rows = workbook["Sheet1"].iter_rows(min_row=2, max_col=43, values_only=True)
        return TableData(boreholes=[
            Borehole(number=str(row[0]), mouth_elevation=row[1], water_elevation=row[2],
                     layers=[Layer(bottom_elevation=row[i], description=row[i + 1] or "")
                             for i in range(3, 39, 2) if row[i] is not None or row[i + 1]],
                     uranium_001=UraniumInterval(top=row[39], bottom=row[40]),
                     uranium_below_001=UraniumInterval(top=row[41], bottom=row[42]))
            for row in rows if row[0] is not None
        ])
    finally:
        workbook.close()


def build_workbook(table: TableData) -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"

    # --- строка заголовков, как в примере «Разрез_1.xlsx» ---
    headers: list[str | None] = [
        "Номер скважины",
        "Абсолютная отметка устья",
        "Абсолютная отметка уровня подземных вод",
    ]
    for i in range(1, MAX_LAYER_PAIRS + 1):
        headers.append(f"Абсолютная отметка подошвы слоя {i}")
        headers.append(f"Описание слоя {i}")
    headers.append("Урановые оруднения с бортовым содержанием 0.01% и более")
    headers.extend([None, "Верхняя граница < 0,01%, м от устья",
                    "Нижняя граница < 0,01%, м от устья"])

    for col, title in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=title)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = BORDER
    ws.merge_cells('AN1:AO1')

    # --- данные ---
    for row_idx, borehole in enumerate(table.boreholes, start=2):
        number = borehole.number
        values: list[object] = [
            int(number) if re.fullmatch(r'0|[1-9][0-9]{0,14}', number) else number,
            borehole.mouth_elevation,
            borehole.water_elevation,
        ]
        for i in range(MAX_LAYER_PAIRS):
            layer = borehole.layers[i] if i < len(borehole.layers) else None
            values.append(layer.bottom_elevation if layer else None)
            values.append(layer.description if layer else None)
        for interval in (borehole.uranium_001, borehole.uranium_below_001):
            values.extend([interval.top, interval.bottom])

        for col, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col, value=value)
            if isinstance(value, str):
                cell.data_type = "s"
            elif isinstance(value, float):
                cell.number_format = "0.00"
            cell.font = CELL_FONT
            cell.border = BORDER
            cell.alignment = LEFT if (col > 3 and col % 2 == 1) or col == 1 else CENTER

    # --- ширины столбцов ---
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 16
    for col in range(4, 3 + MAX_LAYER_PAIRS * 2 + 1):
        letter = get_column_letter(col)
        ws.column_dimensions[letter].width = 13 if col % 2 == 0 else 28
    for col in range(40, 44):
        ws.column_dimensions[get_column_letter(col)].width = 24
    ws.freeze_panes = "B2"
    ws.row_dimensions[1].height = 42

    return wb


def export_to_bytes(table: TableData) -> io.BytesIO:
    buffer = io.BytesIO()
    build_workbook(table).save(buffer)
    buffer.seek(0)
    return buffer
