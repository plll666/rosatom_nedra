import unittest

import numpy as np

from backend.app.evaluation.annotation import Anchor, AnnotatedWell
from backend.app.layers import RockTemplates, horizontal_grid_rows, suggest_layers
from backend.app.models import Borehole


class LayerDetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = RockTemplates()

    def test_contact_projects_to_elevation_but_grid_and_water_are_ignored(self):
        image = np.full((220, 500, 3), 255, dtype=np.uint8)
        image[20:201, 199:202] = 0  # Ствол
        image[60, 140:260] = (0, 80, 160)  # Вода
        image[80, 20:480] = 0  # Горизонт сетки
        image[120, 140:260] = 0  # Геологический контакт
        well = AnnotatedWell(number='42', mouth=Anchor(x=200, y=20), bottom=Anchor(x=200, y=200, text='90'))
        row = Borehole(number='42', mouth_elevation=500)
        grid = horizontal_grid_rows(image, 190, 330)

        proposals = suggest_layers(image, row, well, 18, self.templates, grid)

        self.assertEqual([item['source'] for item in proposals], ['contact'])
        self.assertAlmostEqual(proposals[0]['elevation'], 450, delta=.5)
        self.assertEqual(proposals[0]['lithology_candidates'], [])
        self.assertEqual(row.layers, [])

    def test_faint_contact_requires_visible_support_near_the_axis(self):
        image = np.full((220, 320, 3), 255, dtype=np.uint8)
        image[20:201, 159:162] = 0
        image[80, 126:195] = 228  # Бледная линия рядом со стволом
        image[110, 178:205] = 228  # Штрих вдали от ствола
        well = AnnotatedWell(number='42', mouth=Anchor(x=160, y=20), bottom=Anchor(x=160, y=200, text='90'))
        row = Borehole(number='42', mouth_elevation=500)

        proposals = suggest_layers(image, row, well, 18, self.templates, np.array([], dtype=int))

        self.assertEqual([item['source'] for item in proposals], ['near_axis_contact'])
        self.assertAlmostEqual(proposals[0]['elevation'], 470, delta=.5)

    def test_long_contact_with_interruption_near_well_keeps_its_own_boundary(self):
        image = np.full((220, 430, 3), 255, dtype=np.uint8)
        image[20:201, 199:202] = 0
        image[112, 140:260] = 0
        columns = np.arange(222, 305)
        image[120 + np.rint((columns - 200) * .25).astype(int), columns] = 0
        image[160, 235:313] = 0  # Длинный штрих слишком далёк от ствола.
        well = AnnotatedWell(number='42', mouth=Anchor(x=200, y=20), bottom=Anchor(x=200, y=200, text='90'))
        row = Borehole(number='42', mouth_elevation=500)

        proposals = suggest_layers(image, row, well, 18, self.templates, np.array([], dtype=int))

        self.assertEqual([item['source'] for item in proposals], ['contact', 'extended_contact'])
        self.assertAlmostEqual(proposals[0]['elevation'], 454, delta=.5)
        self.assertAlmostEqual(proposals[1]['elevation'], 450, delta=.5)

    def test_interrupted_contact_requires_aligned_strokes_on_both_sides(self):
        image = np.full((220, 430, 3), 255, dtype=np.uint8)
        image[20:201, 199:202] = 0
        image[92, 178:196] = image[92, 204:222] = 226
        image[92, 238:263] = 226
        image[136, 204:222] = image[136, 238:263] = 226  # Штрихи только справа.
        well = AnnotatedWell(number='42', mouth=Anchor(x=200, y=20), bottom=Anchor(x=200, y=200, text='90'))
        row = Borehole(number='42', mouth_elevation=500)

        proposals = suggest_layers(image, row, well, 20, self.templates, np.array([], dtype=int))

        self.assertEqual([item['source'] for item in proposals], ['interrupted_contact'])
        self.assertAlmostEqual(proposals[0]['elevation'], 464, delta=.5)

    def test_recognizes_repeated_silt_pattern_but_leaves_isolated_evidence_unfilled(self):
        band = np.full((32, 481, 3), 255, dtype=np.uint8)
        for y, offset in ((7, 0), (15, 13), (23, 0)):
            for x in range(offset, band.shape[1] - 15, 25):
                band[y, x:x + 14] = 0

        name, candidates, support = self.templates.classify(band, axis=240, unit=20)
        self.assertEqual(name, 'Алевриты')
        self.assertEqual(candidates[0]['name'], name)
        self.assertEqual(support, 4)

        band[:, :240] = 255
        name, candidates, support = self.templates.classify(band, axis=240, unit=20)
        self.assertEqual(name, '')
        self.assertEqual(candidates[0]['name'], 'Алевриты')
        self.assertEqual(support, 0)
