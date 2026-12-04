import unittest
from pathlib import Path

import numpy as np

from backend.app.anchors import Label, detect_anchors
from backend.app.evaluation.annotation import Annotation
from backend.app.export_xlsx import read_workbook
from backend.app.geometry import calibrate
from backend.app.models import Borehole, Layer, TableData


class GeometryTest(unittest.TestCase):
    def test_find_graphical_anchors_from_labels(self):
        image = np.full((180, 130, 3), 255, dtype=np.uint8)
        image[47:147, 58:61] = 0
        image[146:148, 52:67] = 0
        image[47:49, 52:67] = 0
        for delta in range(8):
            image[39 + delta, [59 - delta, 59 + delta]] = 0
        image[76:79, :, :] = [15, 110, 160]
        elevation = Label('100.50', 35, 10, 84, 35, False, .99)
        depth = Label('50.0', 47, 162, 72, 178, False, .99)
        water = Label('15.0', 68, 55, 100, 73, True, .99)
        matches = [(Borehole(number='123'), elevation, water)]
        wells = detect_anchors(image, matches, [elevation, depth, water])
        self.assertEqual(len(wells), 1)
        self.assertAlmostEqual(wells[0].mouth.y, 47.5, delta=1)
        self.assertAlmostEqual(wells[0].bottom.y, 146.5, delta=1)
        self.assertEqual(wells[0].bottom.text, '50.0')
        self.assertEqual(wells[0].water.y, 77)
        self.assertEqual(detect_anchors(np.full_like(image, 255), matches, [elevation, depth, water]), [])

    def test_scale_control_and_projection(self):
        annotation = Annotation.model_validate({'page': 1, 'width': 100, 'height': 100, 'wells': [
            {'number': '1', 'mouth': {'x': 10, 'y': 10}, 'bottom': {'x': 20, 'y': 90, 'text': '40,0'},
             'water': {'x': 12, 'y': 30}}, {'number': '2', 'mouth': {'x': 20, 'y': 10}}]})
        table = TableData(boreholes=[Borehole(number='1', mouth_elevation=100, water_elevation=89.8,
                                             layers=[Layer(bottom_elevation=80), Layer(bottom_elevation=40)]),
                                     Borehole(number='2', mouth_elevation=100)])
        geometry = calibrate(annotation, table)
        self.assertEqual(len(geometry.wells), 1)
        well = geometry.wells[0]
        self.assertEqual(well.m_per_px, .5)
        self.assertAlmostEqual(well.rms_m, .2)
        self.assertEqual([(p.index, p.x, p.y) for p in well.layers], [(0, 15, 50)])
        table.boreholes[0].mouth_elevation = 102
        self.assertEqual(calibrate(annotation, table).wells[0].layers[0].y, 54)

    def test_demo_anchors_are_independent_of_water_elevation(self):
        sample = Path(__file__).resolve().parents[1] / 'app' / 'sample'
        annotation = Annotation.model_validate_json((sample / 'geometry-anchors.json').read_text(encoding='utf-8'))
        geometry = calibrate(annotation, read_workbook(sample / 'Разрез_1.xlsx'))
        self.assertEqual(len(geometry.wells), 6)
        for well in geometry.wells:
            self.assertIsNotNone(well.rms_m)
            self.assertGreater(well.m_per_px, 0)
            self.assertTrue(well.layers)
