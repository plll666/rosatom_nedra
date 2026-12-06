import unittest
from unittest.mock import patch
import numpy as np
from .caption_axes import pair_header_records, select_header_pair
from .pipeline import extract


def r(text,x,y):return {'text':text,'bbox':[x-20,y,x+20,y+20],'score':.9}


class CaptionTests(unittest.TestCase):
    def test_unrelated_assay_columns_cannot_confirm_well(self):
        records = [
            {'text': '06', 'bbox': [4746, 2561, 4775, 2596], 'score': .96},
            {'text': '0,005', 'bbox': [5035, 2646, 5105, 2681], 'score': .99},
        ]
        self.assertIsNone(select_header_pair(records, 4926, 2962))

    def test_low_and_negative_collar_elevations_are_not_rejected_by_value(self):
        for text in ('0,005', '-12.50'):
            pair = select_header_pair([r('06', 100, 50), r(text, 101, 75)], 100, 105)
            self.assertIsNotNone(pair)
            self.assertEqual(pair['collar'], float(text.replace(',', '.')))

    def test_recovery_prefers_pair_near_shaft_top_within_expanded_window(self):
        records = [r('84', 100, 300), r('100.50', 100, 325),
                   r('06', 100, 650), r('0.005', 100, 675)]
        pair = select_header_pair(records, 100, 200, max_number_y=700)
        self.assertEqual(pair['id_record']['text'], '84')

    def test_table_axis_with_unrelated_numeric_labels_produces_no_well(self):
        records = [r('06', 260, 50), r('0,005', 550, 120)]
        axes = [{'x': 400., 'top': 200., 'bottom': 700., 'length': 500.}]
        with patch('section_engine.pipeline.find_axes', return_value=axes), \
             patch('section_engine.pipeline.augment_axes_from_captions', return_value=(axes, {})), \
             patch('section_engine.pipeline.read_window', return_value=records), \
             patch('section_engine.pipeline.recover_depth_records', return_value=[]):
            result, diagnostics = extract(np.full((800, 800, 3), 255, np.uint8),
                                          [0, 0, 800, 800], object())
        self.assertEqual(result['wells'], [])
        self.assertFalse(next(d for d in diagnostics if 'headers' in d)['accepted'])

    def test_small_identifier_followed_by_decimal_collar_is_a_pair(self):
        pairs=pair_header_records([r('5',100,50),r('1107.50',100,75)])
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0]['collar'],1107.5)

    def test_same_row_or_far_column_cannot_supply_the_collar(self):
        pairs=pair_header_records([r('5',100,50),r('1107.50',300,75),r('90.0',100,50)])
        self.assertEqual(pairs,[])

    def test_decimal_depth_is_not_an_identifier_and_overlap_is_deduplicated(self):
        pair=[r('84',100,50),r('1092.85',100,75)]
        self.assertEqual(len(pair_header_records(pair+pair)),1)
        self.assertEqual(pair_header_records([r('25.0',100,50),r('1092.85',100,75)]),[])


if __name__=='__main__':unittest.main()
