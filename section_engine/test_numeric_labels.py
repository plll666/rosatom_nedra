import unittest
from .pipeline import select_record
from .pipeline import find_axes
from .pipeline import merge_axis_candidates
import cv2
import numpy as np


class NumericLabelTests(unittest.TestCase):
    def test_near_duplicate_axis_fragments_merge_but_stacked_wells_do_not(self):
        records=[{'x':100.,'top':100.,'bottom':500.,'length':400.},
                 {'x':106.,'top':120.,'bottom':490.,'length':370.},
                 {'x':100.,'top':700.,'bottom':1000.,'length':300.}]
        merged=merge_axis_candidates(records)
        self.assertEqual(len(merged),2)
        self.assertEqual(merged[0]['top'],100.)
        self.assertEqual(merged[0]['bottom'],500.)

    def test_faint_thin_shaft_and_short_shaft_survive_reduction(self):
        image=np.full((800,1200,3),255,np.uint8)
        cv2.line(image,(300,100),(300,650),(210,210,210),1)
        cv2.line(image,(850,200),(850,350),(190,190,190),1)
        axes=find_axes(image,[0,0,1200,800])
        self.assertTrue(any(abs(a['x']-300)<5 for a in axes),axes)
        self.assertTrue(any(abs(a['x']-850)<5 for a in axes),axes)

    def record(self,text,x=100,y=100):
        return {'text':text,'score':.99,'bbox':[x-20,y-10,x+20,y+10]}

    def test_one_and_two_digit_well_numbers_are_supported(self):
        for number in ['5','84','7307','8619Г']:
            record,value=select_record([self.record(number)],'number',100,100)
            self.assertIsNotNone(record)
            self.assertEqual(value,number)

    def test_decimal_depths_do_not_become_well_identifiers(self):
        record,value=select_record([self.record('11.0'),self.record('1149.50')],'number',100,100)
        self.assertIsNone(record)
        self.assertIsNone(value)

    def test_integer_number_does_not_become_collar_elevation(self):
        record,value=select_record([self.record('84')],'collar',100,100)
        self.assertIsNone(record)


if __name__=='__main__':unittest.main()
