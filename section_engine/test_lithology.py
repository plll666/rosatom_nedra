"""Unknown patterns and catalog binding must not become invented rock labels."""
import unittest
import cv2
import numpy as np

from .lithology import classify_patch
from .pipeline import extract


class LithologyTests(unittest.TestCase):
    def test_blank_patch_is_unknown(self):
        image=np.full((100,200,3),255,np.uint8)
        out=classify_patch(image,{'classes':[]})
        self.assertEqual(out['status'],'unknown')
        self.assertIsNone(out['class_id'])

    def test_occluded_patch_is_not_a_white_rock(self):
        image=np.full((100,200,3),255,np.uint8)
        out=classify_patch(image,{'classes':[]},np.zeros((100,200),np.uint8))
        self.assertEqual(out['status'],'needs_review')
        self.assertIsNone(out['description'])

    def test_same_symbols_with_different_descriptions_are_ambiguous(self):
        template=np.zeros((31,31),np.uint8)
        cv2.line(template,(5,15),(25,15),255,2)
        cv2.line(template,(15,5),(15,25),255,2)
        image=np.full((100,200,3),255,np.uint8)
        for x in (30,90,150):
            cv2.line(image,(x-10,40),(x+10,40),(0,0,0),2)
            cv2.line(image,(x,30),(x,50),(0,0,0),2)
        catalog={'classes':[{'class_id':str(i),'description':str(i),'loaded_templates':[template]} for i in (1,2)]}
        out=classify_patch(image,catalog)
        self.assertIsNone(out['class_id'])
        self.assertEqual(out['status'],'needs_review')

    def test_clean_repeated_legend_symbol_is_recognized(self):
        template=np.zeros((31,31),np.uint8)
        cv2.line(template,(5,15),(25,15),255,2)
        cv2.line(template,(15,5),(15,25),255,2)
        image=np.full((100,200,3),255,np.uint8)
        for x in (30,90,150):
            cv2.line(image,(x-10,40),(x+10,40),(0,0,0),2)
            cv2.line(image,(x,30),(x,50),(0,0,0),2)
        out=classify_patch(image,{'classes':[{'class_id':'cross','description':'Test symbol',
                                           'loaded_templates':[template]}]})
        self.assertEqual(out['status'],'ok')
        self.assertEqual(out['class_id'],'cross')

    def test_unbound_or_wrong_legend_is_rejected_before_ocr(self):
        image=np.full((100,200,3),255,np.uint8)
        with self.assertRaises(ValueError):
            extract(image,[0,0,200,100],None,catalog={'legend_id':'A'},legend_id='B')
        with self.assertRaises(ValueError):
            extract(image,[0,0,200,100],None,catalog={'legend_id':'A'})


if __name__=='__main__':unittest.main()
