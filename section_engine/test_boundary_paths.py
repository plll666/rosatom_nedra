import unittest
import cv2
import numpy as np
from .boundary_paths import trace_boundary,path_axis_intersection


class BoundaryPathTests(unittest.TestCase):
    def test_curved_faint_line_with_short_gap_is_followed(self):
        rgb=np.full((250,500,3),255,np.uint8)
        xs=np.arange(30,471);ys=(110+15*np.sin((xs-30)/440*np.pi)).astype(int)
        for x,y in zip(xs,ys):
            if not 240<x<255:cv2.circle(rgb,(int(x),int(y)),1,(220,220,220),-1)
        out=trace_boundary(rgb,[[30,110],[470,110]],corridor_px=24,max_gap_px=25)
        self.assertEqual(out['status'],'candidate')
        crossing=path_axis_intersection(out['path_px'],[[250,10],[250,240]])
        self.assertIsNotNone(crossing)
        self.assertAlmostEqual(crossing[1],125,delta=4)
        self.assertGreater(out['longest_bridge_px'],5)

    def test_no_boundary_is_invented_on_blank_or_blue_image(self):
        for color in [(255,255,255),(0,120,220)]:
            rgb=np.full((200,400,3),255,np.uint8)
            cv2.line(rgb,(20,100),(380,100),color,3)
            out=trace_boundary(rgb,[[20,100],[380,100]])
            self.assertEqual(out['status'],'rejected')

    def test_long_missing_span_is_reported_and_rejected(self):
        rgb=np.full((200,400,3),255,np.uint8)
        cv2.line(rgb,(20,100),(140,100),(160,160,160),2)
        cv2.line(rgb,(260,100),(380,100),(160,160,160),2)
        out=trace_boundary(rgb,[[20,100],[380,100]],max_gap_px=35)
        self.assertEqual(out['status'],'rejected')
        self.assertGreater(out['longest_bridge_px'],100)

    def test_axis_outside_path_has_no_intersection(self):
        self.assertIsNone(path_axis_intersection([[0,5],[10,5]],[[20,0],[20,10]]))

    def test_nonmonotonic_control_points_are_rejected(self):
        with self.assertRaises(ValueError):
            trace_boundary(np.zeros((100,100,3),np.uint8),[[10,10],[50,20],[30,30]])


if __name__=='__main__':unittest.main()
