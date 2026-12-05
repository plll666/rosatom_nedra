import unittest
from pathlib import Path

from PIL import Image

from backend.app.export_xlsx import read_workbook
from backend.app.legend import DEMO_ALIASES, LITHOLOGIES, SOURCES, SYMBOLS, UNRESOLVED_DEMO_NAMES


class LegendTest(unittest.TestCase):
    def test_source_images_and_sample_bounds(self):
        app = Path(__file__).resolve().parents[1] / 'app'
        self.assertEqual(sum(item['group'] == 'lithology' and bool(item['samples'].keys() & {'annex-10', 'annex-66'})
                             for item in SYMBOLS), 36)
        self.assertIn('Песчаники отсортированные литифицированные', LITHOLOGIES)
        self.assertEqual(len(SYMBOLS), len({item['id'] for item in SYMBOLS}))
        for source_id, source in SOURCES.items():
            left, top, right, bottom = source['crop']
            with Image.open(app / 'legend_images' / f'{source_id}.png') as image:
                self.assertEqual(image.size, (2 * (right - left), 2 * (bottom - top)))
        for item in SYMBOLS:
            self.assertTrue(item['samples'], item['id'])
            for source_id, sample in item['samples'].items():
                with self.subTest(symbol=item['id'], source=source_id):
                    left, top, right, bottom = SOURCES[source_id]['crop']
                    x0, y0, x1, y1 = sample['bbox']
                    self.assertTrue(left <= x0 < x1 <= right)
                    self.assertTrue(top <= y0 < y1 <= bottom)

    def test_ore_meaning_depends_on_the_legend(self):
        ore = {item['id']: item['samples'] for item in SYMBOLS if item['group'] == 'ore'}
        self.assertEqual(ore['ore-green']['annex-10']['cutoff_category'], 'below_001')
        self.assertEqual(ore['ore-green']['annex-66']['cutoff_category'], 'at_least_001')
        self.assertEqual(ore['ore-red']['annex-66']['meter_percent_min'], 0.075)
        self.assertEqual(ore['ore-green']['annex-66']['meter_percent_max_exclusive'], 0.075)

    def test_every_demo_description_is_matched_or_explicitly_unresolved(self):
        sample = Path(__file__).resolve().parents[1] / 'app' / 'sample' / 'Разрез_1.xlsx'
        names = {layer.description for well in read_workbook(sample).boreholes for layer in well.layers}
        alias_names = {name for names in DEMO_ALIASES.values() for name in names}
        self.assertEqual(names - set(LITHOLOGIES) - alias_names, set(UNRESOLVED_DEMO_NAMES))
