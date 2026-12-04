import unittest
from pathlib import Path

from openpyxl import load_workbook
from pydantic import ValidationError

from backend.app.evaluation.annotation import Annotation
from backend.app.evaluation.metrics import compare_boundaries, edit_counts, evaluate
from backend.app.export_xlsx import export_to_bytes, read_workbook
from backend.app.models import Borehole, Layer, TableData, UraniumInterval

SAMPLE = Path(__file__).resolve().parents[1] / 'app' / 'sample' / 'Разрез_1.xlsx'


class EvaluationTest(unittest.TestCase):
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
        actual = TableData(boreholes=[Borehole(number='321', layers=[Layer(bottom_elevation=15, description='гнейсы')])])
        report = evaluate([(reference, actual, {'321': [['гнейсы', 'граниты']]})])
        self.assertEqual(report['characters']['score'], 1)
        self.assertEqual(report['lithology']['top1'], 0)
        self.assertEqual(report['lithology']['top3'], .5)
        self.assertEqual(report['lithology']['confusion_matrix']['алевриты']['(пропуск)'], 1)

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
