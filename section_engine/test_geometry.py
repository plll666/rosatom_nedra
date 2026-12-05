"""Behaviour checks for the calibration gate and robust anchor rejection."""
import unittest
import numpy as np

from .geometry import fit_calibration


def anchor(well,y,z):
    return {'well_id':well,'point_px':[100.,float(y)],'elevation_m':float(z)}


class CalibrationTests(unittest.TestCase):
    def test_single_well_cannot_establish_profile_consensus(self):
        self.assertIsNone(fit_calibration([anchor('a',0,100),anchor('a',1000,0)]))

    def test_positive_up_scale_and_outlier_rejection(self):
        anchors=[anchor('a',100,90),anchor('a',600,40),
                 anchor('b',200,80),anchor('b',700,30),
                 anchor('c',300,70),anchor('c',800,200)]
        fit=fit_calibration(anchors)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit['offset_m'],100)
        self.assertAlmostEqual(fit['meters_per_pixel'],.1)
        self.assertEqual(fit['inlier_mask'],[True,True,True,True,True,False])

    def test_reversed_elevation_direction_is_not_accepted(self):
        anchors=[anchor('a',100,10),anchor('a',600,60),
                 anchor('b',200,20),anchor('b',700,70)]
        self.assertIsNone(fit_calibration(anchors))


if __name__=='__main__':
    unittest.main()

class ShaftFitTests(unittest.TestCase):
    def test_faint_slanted_bottom_cap_is_recovered(self):
        import cv2
        from .geometry import find_marker
        image=np.full((400,400,3),255,np.uint8)
        cv2.line(image,(203,80),(203,280),(170,170,170),1)
        cv2.line(image,(190,281),(216,279),(170,170,170),1)
        marker=find_marker(image,199,[175,300,235,325],'bottom')
        self.assertIsNotNone(marker)
        self.assertEqual(marker['method'],'terminal_shaft_and_slanted_cap')
        self.assertAlmostEqual(marker['point_px'][1],280,delta=2)

    def test_slanted_contact_crossing_continuing_shaft_is_not_a_cap(self):
        import cv2
        from .geometry import find_marker
        image=np.full((400,400,3),255,np.uint8)
        cv2.line(image,(203,80),(203,330),(170,170,170),1)
        cv2.line(image,(190,281),(216,279),(170,170,170),1)
        self.assertIsNone(find_marker(image,199,[175,300,235,325],'bottom'))

    def test_detached_slanted_hatch_is_not_a_cap(self):
        import cv2
        from .geometry import find_marker
        image=np.full((400,400,3),255,np.uint8)
        cv2.line(image,(190,281),(216,279),(170,170,170),1)
        self.assertIsNone(find_marker(image,199,[175,300,235,325],'bottom'))

    def test_small_collar_triangle_outranks_hatching_dash(self):
        import cv2
        from .geometry import find_marker
        image=np.full((400,400,3),255,np.uint8)
        cv2.polylines(image,[np.array([[195,111],[201,130],[189,130]],np.int32)],True,(30,30,30),1)
        cv2.line(image,(195,131),(195,320),(100,100,100),1)
        cv2.line(image,(185,180),(210,180),(20,20,20),2)
        marker=find_marker(image,195,[170,75,220,95],'collar')
        self.assertIsNotNone(marker)
        self.assertAlmostEqual(marker['point_px'][1],130,delta=3)
        self.assertEqual(marker.get('method'),'closed_collar_triangle')

    def test_short_inclined_borehole_is_supported(self):
        import cv2
        from .geometry import refine_straight_axis
        image=np.full((400,500,3),255,np.uint8)
        cv2.line(image,(220,100),(250,230),(0,0,0),3)
        fit=refine_straight_axis(image,235,100,230,[[210,98,230,103],[240,228,260,233]])
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit['axis'][0][0],220,delta=3)
        self.assertAlmostEqual(fit['axis'][-1][0],250,delta=3)

    def test_tilted_shaft_is_recovered_without_following_neighbour(self):
        import cv2
        from .geometry import refine_straight_axis
        image=np.full((700,600,3),255,np.uint8)
        cv2.line(image,(270,100),(300,600),(0,0,0),3)
        cv2.line(image,(240,100),(240,600),(0,0,0),3)
        fit=refine_straight_axis(image,285,100,600,[[260,98,280,103],[290,598,310,603]])
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit['axis'][0][0],270,delta=3)
        self.assertAlmostEqual(fit['axis'][-1][0],300,delta=3)
        self.assertGreater(fit['observed_support'],.9)

    def test_blank_patch_does_not_invent_an_axis(self):
        from .geometry import refine_straight_axis
        self.assertIsNone(refine_straight_axis(np.full((700,600,3),255,np.uint8),285,100,600))
