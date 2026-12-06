"""Экспорт таблицы в .XLSX по формату примера «Разрез_1.xlsx»."""
from __future__ import annotations

import io
import re
from textwrap import wrap

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink

from .models import MAX_LAYERS_PER_WELL, Borehole, Layer, OreLegend, TableData, UraniumInterval
from .ore import ore_labels

MAX_LAYER_PAIRS = 18  # как в примере: столбцы D–AM
OVERFLOW_SHEET = 'Слои 19+'
OVERFLOW_HEADERS = ('Номер скважины', 'Номер слоя', 'Абсолютная отметка подошвы слоя', 'Описание слоя')

HEADER_FILLS = tuple(PatternFill("solid", fgColor=color) for color in ("233E48", "315860", "3C636B", "544A61"))
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
CELL_FONT = Font(name="Calibri", size=11, color="263C43")
NUMBER_FONT = Font(name="Calibri", size=11, bold=True, color="244D55")
ROW_FILLS = tuple(PatternFill("solid", fgColor=color) for color in ("FFFFFF", "EFF5F3"))
# Excel reads the background color for conditional fills.
MISSING_FILL = PatternFill(bgColor="FFE2ECE8")
MISSING_FONT = Font(color="405A56", bold=True)
BOTTOM = Side(style="thin", color="DEE7E4")
SECTION_EDGE = Side(style="thin", color="BACCC7")
BORDER = Border(bottom=BOTTOM)
SECTION_BORDER = Border(left=SECTION_EDGE, bottom=BOTTOM)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)


def wrapped_lines(text: str, width: int) -> int:
    return sum(max(1, len(wrap(line, width, break_long_words=False, break_on_hyphens=False)))
               for line in text.splitlines())


def blank_formula(reference: str) -> str:
    return f'LEN(TRIM({reference}&""))=0'


def highlight_missing(sheet, column: str, first: int, last: int, counterpart: str | None = None) -> None:
    if first > last:
        return
    empty = blank_formula(f'{column}{first}')
    if counterpart:
        empty = f'AND({empty},NOT({blank_formula(f"{counterpart}{first}")}))'
    sheet.conditional_formatting.add(f'{column}{first}:{column}{last}',
                                     FormulaRule(formula=[empty], fill=MISSING_FILL, font=MISSING_FONT))


def add_check_sheet(workbook: Workbook, issues: list[tuple[str, str, str]]) -> None:
    sheet = workbook.create_sheet('Проверка')
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.tabColor = '617976'
    sheet.merge_cells('A1:D1')
    title = sheet['A1']
    title.value = ('Заполните выделенные ячейки на листах данных по исходному разрезу.'
                   if OVERFLOW_SHEET in workbook else
                   'Заполните выделенные ячейки на листе Sheet1 по исходному разрезу.')
    title.alignment = LEFT
    title.font = CELL_FONT
    sheet.row_dimensions[1].height = 30
    sheet.merge_cells('A2:D2')
    sheet['A2'] = ('Ниже — пропуски на момент выгрузки. Если стереть значение, '
                   'проверьте подсветку на самом листе.')
    sheet['A2'].alignment = LEFT
    sheet['A2'].font = CELL_FONT
    sheet.row_dimensions[2].height = 32
    for column, heading, width in zip('ABCD', ('Скважина', 'Что заполнить', 'Ячейка', 'Статус'), (19, 52, 14, 22)):
        cell = sheet[f'{column}3']
        cell.value = heading
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILLS[0]
        cell.alignment = LEFT
        sheet.column_dimensions[column].width = width
    sheet.row_dimensions[3].height = 24
    sheet.freeze_panes = 'A4'
    if not issues:
        sheet['B4'] = 'Пропусков при выгрузке нет.'
        sheet['B4'].alignment = LEFT
        sheet['B4'].font = CELL_FONT
        sheet.row_dimensions[4].height = 24
        return
    for row, (number, field, address) in enumerate(issues, start=4):
        for col, value in enumerate((number, field, address), start=1):
            cell = sheet.cell(row, col, value)
            cell.data_type = 's'
        reference = address if '!' in address else f'Sheet1!{address}'
        sheet.cell(row, 4, f'=IF({blank_formula(reference)},"Заполните","Заполнено")')
        link = sheet.cell(row, 3)
        link.hyperlink = Hyperlink(ref=link.coordinate, location=reference, display=address)
        for cell in sheet[row]:
            cell.alignment = LEFT
            cell.fill = ROW_FILLS[row % 2]
            cell.font = CELL_FONT
            cell.border = BORDER
        link.font = Font(name='Calibri', size=11, color='244D55', underline='single')
        sheet.row_dimensions[row].height = max(24, 15 * wrapped_lines(field, 45) + 6)
    sheet.conditional_formatting.add(f'D4:D{sheet.max_row}', FormulaRule(
        formula=['D4="Заполните"'], fill=MISSING_FILL, font=MISSING_FONT))


def read_workbook(source) -> TableData:
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        extra_rows = []
        if OVERFLOW_SHEET in workbook:
            sheet = workbook[OVERFLOW_SHEET]
            if next(sheet.iter_rows(max_row=1, max_col=4, values_only=True)) != OVERFLOW_HEADERS:
                raise ValueError(f'Неизвестный формат листа «{OVERFLOW_SHEET}».')
            extra_rows = [row for row in sheet.iter_rows(min_row=2, max_col=4, values_only=True)
                          if any(value is not None for value in row)]
        extended = {str(row[0]) for row in extra_rows}
        main = workbook['Sheet1']
        headers = next(main.iter_rows(max_row=1, values_only=True))
        count_column = headers.index('Количество слоёв') if 'Количество слоёв' in headers else None
        rows = main.iter_rows(min_row=2, max_col=max(43, len(headers)), values_only=True)
        def layers(row):
            if count_column is None:
                return [Layer(bottom_elevation=row[i], description=row[i + 1] or '')
                        for i in range(3, 39, 2) if row[i] is not None or row[i + 1] or str(row[0]) in extended]
            count = row[count_column]
            if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= MAX_LAYERS_PER_WELL:
                raise ValueError('Неверное количество слоёв на листе Sheet1.')
            columns = [3 + 2 * i if i < MAX_LAYER_PAIRS else 43 + 2 * (i - MAX_LAYER_PAIRS) for i in range(count)]
            if any(i + 1 >= count_column for i in columns):
                raise ValueError('Недостаточно колонок для указанного количества слоёв.')
            return [Layer(bottom_elevation=row[i], description=row[i + 1] or '') for i in columns]
        table = TableData(boreholes=[
            Borehole(number=str(row[0]), mouth_elevation=row[1], water_elevation=row[2],
                     layers=layers(row),
                     uranium_001=UraniumInterval(top=row[39], bottom=row[40]),
                     uranium_below_001=UraniumInterval(top=row[41], bottom=row[42]))
            for row in rows if row[0] is not None
        ])
        wells = {well.number: well for well in table.boreholes}
        for number, index, bottom, description in extra_rows:
            well = wells.get(str(number))
            if (well is None or not isinstance(index, int) or isinstance(index, bool)
                    or index != len(well.layers) + 1 or index > MAX_LAYERS_PER_WELL):
                raise ValueError(f'Неверный порядок слоёв на листе «{OVERFLOW_SHEET}».')
            well.layers.append(Layer(bottom_elevation=bottom, description=description or ''))
        return table
    finally:
        workbook.close()


def add_layer_overflow_sheet(workbook: Workbook, table: TableData, issues: list[tuple[str, str, str]]) -> None:
    extended = [(row, well) for row, well in enumerate(table.boreholes, 2)
                if len(well.layers) > MAX_LAYER_PAIRS]
    if not extended:
        return
    sheet = workbook.create_sheet(OVERFLOW_SHEET)
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = 'C2'
    for column, title, width in zip('ABCD', OVERFLOW_HEADERS, (19, 14, 24, 60)):
        cell = sheet[f'{column}1']
        cell.value, cell.font, cell.fill, cell.alignment = title, HEADER_FONT, HEADER_FILLS[1], CENTER
        sheet.column_dimensions[column].width = width
    sheet.row_dimensions[1].height = 42
    for source_row, well in extended:
        first_row = sheet.max_row + 1
        number = workbook['Sheet1'].cell(source_row, 1)
        number.comment = Comment(f'Всего слоёв: {len(well.layers)}. Слои после 18-го находятся '
                                 f'на листе «{OVERFLOW_SHEET}».', 'Росатом Недра')
        number.hyperlink = Hyperlink(ref=number.coordinate, location=f"'{OVERFLOW_SHEET}'!A{first_row}")
        for index, layer in enumerate(well.layers[MAX_LAYER_PAIRS:], MAX_LAYER_PAIRS + 1):
            row = sheet.max_row + 1
            for col, value in enumerate((well.number, index, layer.bottom_elevation, layer.description), 1):
                cell = sheet.cell(row, col, value)
                if isinstance(value, str):
                    cell.data_type = 's'
                elif isinstance(value, float):
                    cell.number_format = '0.00'
                cell.font, cell.fill, cell.border = CELL_FONT, ROW_FILLS[row % 2], BORDER
                cell.alignment = LEFT if col in (1, 4) else CENTER
                if (col == 3 and value is None) or (col == 4 and not value.strip()):
                    field = f'{"Абсолютная отметка подошвы" if col == 3 else "Описание"} слоя {index}'
                    cell.comment = Comment(f'Заполните значение по исходному разрезу: {field}.', 'Росатом Недра')
                    issues.append((well.number, field, f"'{OVERFLOW_SHEET}'!{cell.coordinate}"))
            sheet.row_dimensions[row].height = min(409, max(25, 15 * wrapped_lines(layer.description, 55) + 8))
    sheet.auto_filter.ref = sheet.dimensions
    for col in ('C', 'D'):
        highlight_missing(sheet, col, 2, sheet.max_row)


def build_workbook(table: TableData, *, ore_legend: OreLegend | None = None) -> Workbook:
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
    legends = {well.ore_legend or ore_legend or 'annex-10' for well in table.boreholes}
    mixed = len(legends) > 1
    header_legend = next(iter(legends)) if len(legends) == 1 else ore_legend
    first_threshold, second_threshold = ('красный контур', 'зелёный контур') if mixed else ore_labels(header_legend)
    if mixed:
        headers.append('Урановые оруднения: красный контур, порог в примечании к строке')
    elif header_legend == 'annex-66':
        headers.append(f'Урановые оруднения: {first_threshold} при бортовом содержании 0,01%')
    else:
        headers.append('Урановые оруднения с бортовым содержанием 0.01% и более')
    headers.extend([None, f'Верхняя граница {second_threshold}, м от устья',
                    f'Нижняя граница {second_threshold}, м от устья'])

    widths = [17, 19, 22] + [18, 36] * MAX_LAYER_PAIRS + [19, 19, 21, 21]
    layer_capacity = max(MAX_LAYER_PAIRS, max((len(well.layers) for well in table.boreholes), default=0))
    for index in range(MAX_LAYER_PAIRS + 1, layer_capacity + 1):
        headers.extend([f'Абсолютная отметка подошвы слоя {index}', f'Описание слоя {index}'])
        widths.extend([18, 36])
    if layer_capacity > MAX_LAYER_PAIRS:
        headers.append('Количество слоёв')
        widths.append(17)
    header_lines = 1
    for col, (title, width) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=1, column=col, value=title)
        cell.font = HEADER_FONT
        group = 0 if col <= 3 else 3 if 40 <= col <= 43 else 1 + ((col - 4) // 2) % 2
        cell.fill = HEADER_FILLS[group]
        cell.alignment = CENTER
        ws.column_dimensions[get_column_letter(col)].width = width
        if title:
            available_width = width + widths[col] if col == 40 else width
            header_lines = max(header_lines, wrapped_lines(title, available_width - 4))
    ws.merge_cells('AN1:AO1')
    ws['A1'].comment = Comment('Заливка отмечает пропуск обязательного значения. Заполните его по разрезу. '
                              'Пустая отметка воды и пары для отсутствующих слоёв и интервалов допустимы.', 'Росатом Недра')

    layer_counts = []
    interval_rows = {40: set(), 42: set()}
    issues = []
    for row_idx, borehole in enumerate(table.boreholes, start=2):
        number = borehole.number
        values: list[object] = [
            int(number) if re.fullmatch(r'0|[1-9][0-9]{0,14}', number) else number,
            borehole.mouth_elevation,
            borehole.water_elevation,
        ]
        missing = {2} if borehole.mouth_elevation is None else set()
        expected_layers = max(1, len(borehole.layers))
        layer_counts.append(expected_layers)
        row_lines = max(1, wrapped_lines(number, widths[0] - 3))
        for i in range(MAX_LAYER_PAIRS):
            layer = borehole.layers[i] if i < len(borehole.layers) else None
            values.append(layer.bottom_elevation if layer else None)
            values.append(layer.description if layer else None)
            if i < expected_layers:
                if not layer or layer.bottom_elevation is None:
                    missing.add(4 + 2 * i)
                if not layer or not layer.description.strip():
                    missing.add(5 + 2 * i)
                else:
                    row_lines = max(row_lines, wrapped_lines(layer.description, widths[4] - 5))
        for col, interval in ((40, borehole.uranium_001), (42, borehole.uranium_below_001)):
            values.extend([interval.top, interval.bottom])
            if interval.top is not None or interval.bottom is not None:
                interval_rows[col].add(row_idx)
                if interval.top is None:
                    missing.add(col)
                if interval.bottom is None:
                    missing.add(col + 1)

        for index in range(MAX_LAYER_PAIRS, layer_capacity):
            layer = borehole.layers[index] if index < len(borehole.layers) else None
            values.extend([layer.bottom_elevation if layer else None, layer.description if layer else None])
            col = 44 + 2 * (index - MAX_LAYER_PAIRS)
            if layer is not None:
                if layer.bottom_elevation is None:
                    missing.add(col)
                if not layer.description.strip():
                    missing.add(col + 1)
                row_lines = max(row_lines, wrapped_lines(layer.description, 31))
        if layer_capacity > MAX_LAYER_PAIRS:
            values.append(len(borehole.layers))

        for col, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col, value=value)
            if isinstance(value, str):
                cell.data_type = "s"
            elif isinstance(value, float):
                cell.number_format = "0.00"
            cell.font = NUMBER_FONT if col == 1 else CELL_FONT
            cell.fill = ROW_FILLS[row_idx % 2]
            cell.border = SECTION_BORDER if col >= 4 and col % 2 == 0 else BORDER
            cell.alignment = LEFT if col == 1 or (col >= 4 and col % 2 == 1 and col not in (41, 43)) else CENTER
            if col in missing:
                field = headers[col - 1] if col not in (40, 41) else f'{"Верхняя" if col == 40 else "Нижняя"} граница {first_threshold}'
                cell.comment = Comment(f'Заполните значение по исходному разрезу: {field}.', 'Росатом Недра')
                issues.append((number, field, cell.coordinate))
            elif mixed and col in (40, 41, 42, 43) and value is not None:
                threshold = ore_labels(borehole.ore_legend or ore_legend)[(col - 40) // 2]
                cell.comment = Comment(f'Порог для этой скважины: {threshold}.', 'Росатом Недра')
        ws.row_dimensions[row_idx].height = min(409, max(25, 15 * row_lines + 8))

    last_row = len(table.boreholes) + 1
    for col in ('A', 'B'):
        highlight_missing(ws, col, 2, last_row)
    for col in [*range(4, 44, 2), *range(44, 44 + 2 * (layer_capacity - MAX_LAYER_PAIRS), 2)]:
        left, right = map(get_column_letter, (col, col + 1))
        highlight_missing(ws, left, 2, last_row, right)
        highlight_missing(ws, right, 2, last_row, left)
        if col < 40 or col >= 44:
            layer_number = (col - 4) // 2 + 1 if col < 40 else MAX_LAYER_PAIRS + (col - 44) // 2 + 1
            rows = (row for row, count in enumerate(layer_counts, start=2) if count >= layer_number)
        else:
            rows = sorted(interval_rows[col])
        # Относительная ссылка проверяет каждую ячейку ожидаемой пары отдельно.
        for row in rows:
            first, second = ws.cell(row, col), ws.cell(row, col + 1)
            ws.conditional_formatting.add(f'{first.coordinate}:{second.coordinate}', FormulaRule(
                formula=[blank_formula(first.coordinate)], fill=MISSING_FILL, font=MISSING_FONT))

    ws.freeze_panes = "D2"
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.tabColor = "315860"
    ws.row_dimensions[1].height = 15 * header_lines + 12

    return wb


def export_to_bytes(table: TableData, *, ore_legend: OreLegend | None = None) -> io.BytesIO:
    buffer = io.BytesIO()
    build_workbook(table, ore_legend=ore_legend).save(buffer)
    buffer.seek(0)
    return buffer
