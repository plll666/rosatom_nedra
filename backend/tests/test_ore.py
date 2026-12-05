import unittest

import numpy as np

from backend.app.anchors import Label
from backend.app.evaluation.annotation import Anchor, AnnotatedWell
from backend.app.models import Borehole, TableData
from backend.app.ore import extract_ore


class OreExtractionTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((230, 260, 3), 255, dtype=np.uint8)
        self.well = AnnotatedWell(number='42', mouth=Anchor(x=100, y=20), bottom=Anchor(x=100, y=220, text='100'))
        self.table = TableData(boreholes=[Borehole(number='42')])

    def detect(self, labels):
        return extract_ore(self.image, labels, self.table, [self.well], {'42': 20})

    def mark(self, top, bottom, colour, result):
        self.image[[20 + 2 * top, 20 + 2 * bottom], 102:112] = colour
        return Label(f'{top}.00-{bottom}.00-{bottom-top}.00-0.012-{result}', 80, 224, 120, 229, False, .98)

    def test_two_thresholds_and_unknown_legend(self):
        red = self.mark(10, 20, (225, 0, 0), '0.120')
        green = self.mark(40, 44, (0, 180, 0), '0.048')
        unknown, legend = self.detect([red])
        self.assertIsNone(legend)
        self.assertFalse(unknown['42'][0]['filled'])

        result, legend = self.detect([red, green])

        self.assertEqual(legend, 'annex-66')
        self.assertTrue(all(item['filled'] for item in result['42']))
        row = self.table.boreholes[0]
        self.assertEqual((row.uranium_001.top, row.uranium_001.bottom), (10, 20))
        self.assertEqual((row.uranium_below_001.top, row.uranium_below_001.bottom), (40, 44))

    def test_multiple_intervals_and_unconfirmed_colour_are_not_autofilled(self):
        first = self.mark(40, 44, (0, 180, 0), '0.048')
        second = self.mark(50, 54, (0, 180, 0), '0.048')
        wrong = self.mark(60, 70, (0, 180, 0), '0.120')
        unmarked = Label('80.00-90.00-10.00-0.012-0.120', 80, 224, 120, 229, False, .98)

        caption = Label('метропроцент 0,075', 180, 210, 250, 225, False, .98)
        proposals, legend = self.detect([first, second, wrong, unmarked, caption])
        result = proposals['42']

        self.assertEqual(legend, 'annex-66')
        self.assertEqual([item['field'] for item in result], ['uranium_below_001', 'uranium_below_001', None])
        self.assertTrue(all(not item['filled'] for item in result))
        self.assertIsNone(self.table.boreholes[0].uranium_below_001.top)

    def test_annex_10_red_contour_below_metro_threshold(self):
        red = self.mark(10, 12, (225, 0, 0), '0.024')
        proposals, legend = self.detect([red])

        self.assertEqual(legend, 'annex-10')
        self.assertTrue(proposals['42'][0]['filled'])
        self.assertEqual(self.table.boreholes[0].ore_legend, 'annex-10')
