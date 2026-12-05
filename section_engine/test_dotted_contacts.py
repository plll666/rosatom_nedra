import unittest
import cv2,numpy as np
from .dotted_contacts import find_dotted_chains,intersect_dotted_chains

class DottedTests(unittest.TestCase):
 def setUp(self):
  self.rgb=np.full((600,1000,3),255,np.uint8)
  self.well=dict(axis=[[500.,50.],[500.,550.]])
 def detect(self):
  chains,_=find_dotted_chains(self.rgb,[0,0,1000,600],[self.well],dict(candidates=[]))
  return intersect_dotted_chains(self.well['axis'],chains)
 def dots(self,f,color=(70,70,70)):
  for x in range(50,950,9):cv2.circle(self.rgb,(x,round(f(x))),1,color,-1)
 def test_curved_dots_cross_shaft(self):
  self.dots(lambda x:300+.00015*(x-500)**2)
  cv2.line(self.rgb,(500,50),(500,550),(30,30,30),2)
  self.assertTrue(any(abs(c['point_px'][1]-300)<2 for c in self.detect()))
 def test_tilted_axis(self):
  self.well['axis']=[[480.,50.],[530.,550.]]
  self.dots(lambda x:250+.1*x)
  contacts=self.detect();self.assertTrue(contacts)
  p=min(contacts,key=lambda c:abs(c['point_px'][1]-300))['point_px']
  self.assertAlmostEqual(p[0],475+.1*p[1],places=6)
  self.assertAlmostEqual(p[1],250+.1*p[0],delta=2)
 def test_blank_and_solid_line_do_not_become_dotted(self):
  self.assertEqual(self.detect(),[])
  cv2.line(self.rgb,(50,300),(950,300),(70,70,70),2)
  self.assertEqual(self.detect(),[])
 def test_colored_dots_are_not_neutral_contacts(self):
  self.dots(lambda x:300,color=(120,190,130));self.assertEqual(self.detect(),[])
 def test_sparse_texture_dots(self):
  for x in range(40,980,45):
   for y in range(70,550,40):cv2.circle(self.rgb,(x,y),1,(70,70,70),-1)
  self.assertEqual(self.detect(),[])
 def test_dense_texture_dots(self):
  for x in range(50,950,9):
   for y in range(80,520,15):cv2.circle(self.rgb,(x,y),1,(70,70,70),-1)
  self.assertEqual(self.detect(),[])
 def test_two_close_dotted_contacts_survive(self):
  self.dots(lambda x:300);self.dots(lambda x:306)
  contacts=self.detect()
  self.assertTrue(any(abs(c['point_px'][1]-300)<2 for c in contacts))
  self.assertTrue(any(abs(c['point_px'][1]-306)<2 for c in contacts))
 def test_short_dot_sequence_is_not_contact(self):
  for x in range(440,570,9):cv2.circle(self.rgb,(x,300),1,(70,70,70),-1)
  self.assertEqual(self.detect(),[])
 def test_long_gap_cannot_cross_without_observed_marks(self):
  for x in list(range(50,400,9))+list(range(600,950,9)):
   cv2.circle(self.rgb,(x,300),1,(70,70,70),-1)
  self.assertEqual(self.detect(),[])
 def test_one_sided_dots_do_not_create_contact(self):
  for x in range(50,480,9):cv2.circle(self.rgb,(x,300),1,(70,70,70),-1)
  self.assertEqual(self.detect(),[])
 def test_source_pixels_remain_unchanged(self):
  self.dots(lambda x:300)
  original=self.rgb.copy();self.detect()
  np.testing.assert_array_equal(self.rgb,original)
if __name__=='__main__':unittest.main()
