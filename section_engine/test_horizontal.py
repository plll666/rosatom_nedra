import unittest
import cv2
import numpy as np
from .horizontal import infer_horizontal_scale,apply_local_positions,propose_ruler_windows


class HorizontalTests(unittest.TestCase):
    def test_ruler_proposal_rejects_long_table_columns(self):
        image=np.full((1000,1600,3),255,np.uint8)
        cv2.line(image,(1000,850),(1500,850),(0,0,0),2)
        for x in range(1000,1501,100):cv2.line(image,(x,830),(x,857),(0,0,0),2)
        self.assertEqual(len(propose_ruler_windows(image)),1)
        table=np.full_like(image,255)
        for y in (750,800,850,900):cv2.line(table,(1000,y),(1500,y),(0,0,0),2)
        for x in range(1000,1501,100):cv2.line(table,(x,700),(x,950),(0,0,0),2)
        self.assertEqual(propose_ruler_windows(table),[])

    def sample(self):
        rgb=np.full((600,1000,3),255,np.uint8);records=[]
        cv2.line(rgb,(100,450),(600,450),(0,0,0),2)
        for i in range(6):
            x=100+i*100;cv2.line(rgb,(x,430),(x,455),(0,0,0),2)
            records.append({'text':str(i*10)+('м' if i==5 else ''),'bbox':[x-15,395,x+15,425],'score':.9})
        return rgb,records

    def test_numbers_and_observed_ticks_recover_metric_scale(self):
        rgb,records=self.sample();observation,_=infer_horizontal_scale(rgb,records)
        self.assertIsNotNone(observation)
        self.assertAlmostEqual(observation['meters_per_pixel'],.1,delta=.002)

    def test_text_alone_does_not_create_a_ruler(self):
        rgb,records=self.sample()
        self.assertIsNone(infer_horizontal_scale(np.full_like(rgb,255),records)[0])

    def test_unitless_numbers_do_not_infer_meters(self):
        rgb,records=self.sample();records[-1]['text']='50'
        self.assertIsNone(infer_horizontal_scale(rgb,records)[0])

    def test_positions_are_local_and_blank_scale_preserves_unknowns(self):
        wells=[{'id':'a','axis':[[200,20],[200,100]],'position':{'x_m':None,'y_m':None,'crs':'local'}},
               {'id':'b','axis':[[600,20],[600,100]],'position':{'x_m':None,'y_m':None,'crs':'local'}}]
        self.assertIsNone(apply_local_positions(wells,{},None))
        c={};reference=apply_local_positions(wells,c,{'meters_per_pixel':.1})
        self.assertEqual(wells[1]['position']['x_m'],40.)
        self.assertEqual(reference['origin_well_id'],'a')


if __name__=='__main__':unittest.main()
