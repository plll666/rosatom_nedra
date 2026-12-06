import unittest
from pathlib import Path

from openpyxl import load_workbook
from pydantic import ValidationError

from backend.app.evaluation.annotation import Annotation
from backend.app.evaluation.metrics import compare_boundaries, edit_counts, evaluate
from backend.app.export_xlsx import OVERFLOW_SHEET, export_to_bytes, read_workbook
from backend.app.models import Borehole, Layer, TableData, UraniumInterval
from backend.app.scripts.evaluate_headings import check_water_marks

SAMPLE = Path(__file__).resolve().parents[1] / 'app' / 'sample' / 'Разрез_1.xlsx'


class EvaluationTest(unittest.TestCase):
    def test_water_mark_check_counts_misplaced_and_unexpected_marks(self):
        raster = {'width': 100, 'height': 100}
        truth = {'water_raster': raster, 'wells': [
            {'number': '100', 'water_y': 15}, {'number': '200', 'water_y': 60},
            {'number': '300', 'water_y': None}, {'number': '400', 'water_y': 22},
        ]}
        evidence = {**raster, 'anchors': [
            {'number': '100', 'water': {'y': 18}}, {'number': '200', 'water': {'y': 56}},
            {'number': '300', 'water': {'y': 30}}, {'number': '500', 'water': {'y': 22}},
        ]}
        report = check_water_marks(truth, evidence)
        self.assertEqual((report['matched'], report['false_positives'], report['false_negatives']), (1, 3, 2))
        self.assertEqual(report['precision'], .25)
        self.assertEqual(report['recall'], 1 / 3)

    def test_edit_counts(self):
        self.assertEqual(edit_counts('123', '193'), (1, 0, 0))
        self.assertEqual(edit_counts('123', '12'), (0, 1, 0))
        self.assertEqual(edit_counts('123', '1234'), (0, 0, 1))

    def test_boundaries_maximize_matches(self):
        expected = [Layer(bottom_elevation=1), Layer(bottom_elevation=1.5)]
        predicted = [Layer(bottom_elevation=.6), Layer(bottom_elevation=1.1)]
        self.assertEqual(compare_boundaries(expected, predicted), {0: 0, 1: 1})

    def test_ranking_and_missing_layers(self):
        reference = TableData(boreholes=[Borehole(number='321', layers=[
            Layer(bottom_elevation=15, description='граниты'), Layer(bottom_elevation=10, description='алевриты')])])
        actual = TableData(boreholes=[Borehole(number='321', layers=[
            Layer(bottom_elevation=15, description='гнейсы'), Layer(bottom_elevation=7)])])
        report = evaluate([(reference, actual, {'321': [['гнейсы', 'граниты']]})])
        self.assertEqual(report['characters']['score'], 1)
        self.assertEqual(report['lithology']['top1'], 0)
        self.assertEqual(report['lithology']['top3'], .5)
        self.assertEqual(report['lithology']['confusion_matrix']['алевриты']['(пропуск)'], 1)
        self.assertEqual(report['boundaries']['wells'], [{
            'sheet_index': 0, 'reference_number': '321', 'predicted_number': '321',
            'matched': 1, 'reference': 2, 'predicted': 2,
            'missed_elevations_m': [10], 'extra_elevations_m': [7],
        }])

    def test_annotation_requires_points_inside_image(self):
        with self.assertRaises(ValidationError):
            Annotation.model_validate({'page': 1, 'width': 20, 'height': 20,
                                       'wells': [{'number': '321', 'mouth': {'x': 20, 'y': 1}}]})

    def test_workbook_round_trip(self):
        source = load_workbook(SAMPLE, data_only=True)
        output = load_workbook(export_to_bytes(read_workbook(SAMPLE)), data_only=True)
        try:
            self.assertEqual(list(source.active.iter_rows(max_col=41, values_only=True)),
                             list(output.active.iter_rows(max_col=41, values_only=True)))
            self.assertEqual(str(source.active.merged_cells), str(output.active.merged_cells))
        finally:
            source.close()
            output.close()

    def test_export_preserves_leading_zero_and_text(self):
        table = TableData(boreholes=[Borehole(number='0321', layers=[Layer(description='=1+1')],
                                            uranium_below_001=UraniumInterval(top=2, bottom=3))])
        output = load_workbook(export_to_bytes(table))
        try:
            sheet = output.active
            self.assertEqual(sheet['A2'].value, '0321')
            self.assertEqual(sheet['E2'].data_type, 's')
            self.assertEqual((sheet['AP2'].value, sheet['AQ2'].value), (2, 3))
        finally:
            output.close()

    def test_large_well_round_trip_preserves_all_layers_and_ore_columns(self):
        table = TableData(boreholes=[Borehole(number='007', mouth_elevation=100,
            layers=[Layer(bottom_elevation=99-i, description='=1+1' if i == 25 else f'Порода {i+1}')
                    for i in range(26)],
            uranium_001=UraniumInterval(top=5, bottom=6),
            uranium_below_001=UraniumInterval(top=8, bottom=9))])
        data = export_to_bytes(table)
        output = load_workbook(data)
        try:
            main, extra = output['Sheet1'], output[OVERFLOW_SHEET]
            self.assertEqual(main.max_column, 43)
            self.assertEqual(main['AM2'].value, 'Порода 18')
            self.assertEqual([main.cell(2, col).value for col in range(40, 44)], [5, 6, 8, 9])
            self.assertIn(OVERFLOW_SHEET, main['A2'].hyperlink.location)
            self.assertEqual(extra.max_row, 9)
            self.assertEqual(tuple(cell.value for cell in extra[2]), ('007', 19, 81, 'Порода 19'))
            self.assertEqual(extra['D9'].value, '=1+1')
            self.assertEqual(extra['D9'].data_type, 's')
        finally:
            output.close()
        data.seek(0)
        self.assertEqual(read_workbook(data), table)

    def test_overflow_round_trip_keeps_missing_layers_for_multiple_wells(self):
        table = TableData(boreholes=[
            Borehole(number='007', mouth_elevation=100, layers=[Layer() for _ in range(26)]),
            Borehole(number='008', mouth_elevation=101, layers=[Layer(description='Пески') for _ in range(19)]),
        ])
        data = export_to_bytes(table)
        output = load_workbook(data)
        try:
            extra, checks = output[OVERFLOW_SHEET], output['Проверка']
            self.assertEqual(extra.max_row, 10)
            self.assertEqual([extra.cell(row, 2).value for row in range(2, 10)], list(range(19, 27)))
            self.assertEqual((extra['A10'].value, extra['B10'].value), ('008', 19))
            self.assertIsNotNone(extra['D2'].comment)
            refs = {checks.cell(row, 3).hyperlink.location: checks.cell(row, 4).value
                    for row in range(4, checks.max_row+1)}
            address = f"'{OVERFLOW_SHEET}'!D2"
            self.assertIn(address, refs)
            self.assertIn(address, refs[address])
        finally:
            output.close()
        data.seek(0)
        self.assertEqual(read_workbook(data), table)

    def test_export_flags_missing_values_and_keeps_unused_pairs_optional(self):
        table = TableData(boreholes=[
            Borehole(number='321', water_elevation=0, layers=[Layer(description='Пески')],
                     uranium_below_001=UraniumInterval(top=0)),
            Borehole(number='322', mouth_elevation=100),
        ])
        output = load_workbook(export_to_bytes(table))
        try:
            sheet = output['Sheet1']
            issues = output['Проверка']
            self.assertEqual(sheet.freeze_panes, 'D2')
            self.assertTrue(sheet['C1'].alignment.wrap_text)
            self.assertGreater(sheet.row_dimensions[1].height, 42)
            self.assertEqual(sheet['C2'].value, 0)
            self.assertIsNone(sheet['B2'].value)
            warned = {cell.coordinate for row in sheet.iter_rows(min_row=2) for cell in row if cell.comment}
            self.assertEqual(warned, {'B2', 'D2', 'AQ2', 'D3', 'E3'})
            self.assertNotIn('C2:C3', {str(rule.sqref) for rule in sheet.conditional_formatting})
            self.assertEqual({cell.value for (cell,) in issues.iter_rows(min_row=4, min_col=3, max_col=3)}, warned)
            self.assertEqual(issues['C4'].hyperlink.location, 'Sheet1!B2')
            self.assertIn('Sheet1!B2', issues['D4'].value)
            self.assertEqual(sheet.conditional_formatting['D2:E2'][0].formula, ['LEN(TRIM(D2&""))=0'])
            self.assertEqual(sheet.conditional_formatting['AN2:AN3'][0].formula,
                             ['AND(LEN(TRIM(AN2&""))=0,NOT(LEN(TRIM(AO2&""))=0))'])
        finally:
            output.close()
