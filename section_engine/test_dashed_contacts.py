"""Dash contours must retain geometry without turning hatch rows into layers."""
import unittest
import cv2
import numpy as np
from .dashed_contacts import find_dash_chains,intersect_dash_chains

class DashedContactsTests(unittest.TestCase):
 def setUp(self):
  self.rgb=np.full((650,1100,3),255,np.uint8);self.well={'axis':[[550.,50.],[550.,600.]]}
 def dash(self,f,color=(90,90,90)):
  for x in range(40,1050,28):cv2.line(self.rgb,(x,round(f(x))),(x+20,round(f(x+20))),color,1)
 def detect(self):
  chains,_=find_dash_chains(self.rgb,[0,0,1100,650],[self.well],dict(candidates=[]))
  return intersect_dash_chains(self.well['axis'],chains)
 def test_curved_dash_contour_crosses_axis(self):
  self.dash(lambda x:330+.00013*(x-550)**2)
  cv2.line(self.rgb,(550,50),(550,600),(40,40,40),2)
  self.assertTrue(any(abs(c['point_px'][1]-330)<2 for c in self.detect()))
 def test_tilted_axis(self):
  self.well['axis']=[[520.,50.],[575.,600.]];self.dash(lambda x:280+.1*x)
  contacts=self.detect();self.assertTrue(contacts)
  x,y=min(contacts,key=lambda c:abs(c['point_px'][1]-335))['point_px']
  self.assertAlmostEqual(x,515+.1*y,places=6);self.assertAlmostEqual(y,280+.1*x,delta=2)
 def test_dense_hatching_rows_are_ambiguous(self):
  for y in range(100,570,25):self.dash(lambda x,y=y:y)
  self.assertEqual(len(self.detect()),0)
 def test_solid_line_and_blank_do_not_become_dashes(self):
  self.assertEqual(len(self.detect()),0)
  cv2.line(self.rgb,(40,330),(1050,330),(90,90,90),1);self.assertEqual(len(self.detect()),0)
 def test_colored_dashes(self):
  self.dash(lambda x:330,color=(130,190,140));self.assertEqual(len(self.detect()),0)
 def test_no_supported_connection_across_long_gap(self):
  self.dash(lambda x:330);self.rgb[:,440:660]=255;self.assertEqual(len(self.detect()),0)
 def test_source_pixels_are_immutable(self):
  self.dash(lambda x:330);before=self.rgb.copy();self.detect();np.testing.assert_array_equal(before,self.rgb)
 def test_two_close_real_contours_survive(self):
  self.dash(lambda x:330);self.dash(lambda x:336)
  c=self.detect();self.assertTrue(any(abs(q['point_px'][1]-330)<2 for q in c));self.assertTrue(any(abs(q['point_px'][1]-336)<2 for q in c))
if __name__=='__main__':unittest.main()
