import unittest
from .caption_axes import pair_header_records


def r(text,x,y):return {'text':text,'bbox':[x-20,y,x+20,y+20],'score':.9}


class CaptionTests(unittest.TestCase):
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
