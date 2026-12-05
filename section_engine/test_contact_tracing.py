"""Weak gray contacts, colored curves and a tilted well on unseen synthetic data."""
import unittest

import cv2
import numpy as np

from .contact_tracing import find_contacts_lsd, find_contacts_hybrid, same_stroke
from .layers import build_layers


def contact(y, slope=0.0, x=500., length=840.):
    """One hypothesis: a point on the axis and its longest supporting segment."""
    return {'point_px': [x, y],
            'segments': [{'length_px': length,
                          'segment': [[80., y - slope*420.], [920., y + slope*420.]]}]}


class SameStrokeTests(unittest.TestCase):
    """The merge predicate must join two sightings of one drawn line only."""

    def setUp(self):
        self.rgb = np.full((700, 1000, 3), 255, np.uint8)

    def test_shaft_does_not_hide_two_close_contacts(self):
        cv2.line(self.rgb,(500,100),(500,600),(40,40,40),3)
        cv2.line(self.rgb,(80,300),(920,300),(70,70,70),1)
        cv2.line(self.rgb,(80,305),(920,305),(70,70,70),1)
        self.assertFalse(same_stroke(contact(300.),contact(305.),self.rgb))

    def test_shaft_and_duplicate_estimates_of_one_contact_are_merged(self):
        cv2.line(self.rgb,(500,100),(500,600),(40,40,40),3)
        cv2.line(self.rgb,(80,300),(920,300),(70,70,70),2)
        self.assertTrue(same_stroke(contact(300.),contact(303.),self.rgb))

    def test_blank_pixels_do_not_prove_duplicate_stroke(self):
        self.assertFalse(same_stroke(contact(300.),contact(303.),self.rgb))


    def test_single_drawn_line_with_two_estimates_is_one_stroke(self):
        cv2.line(self.rgb, (80, 300), (920, 300), (70, 70, 70), 2)
        self.assertTrue(same_stroke(contact(300.), contact(303.), self.rgb))

    def test_two_real_lines_five_px_apart_are_not_one_stroke(self):
        # The reference holds genuine boundary pairs about 0.64 m (~5 px) apart.
        cv2.line(self.rgb, (80, 300), (920, 300), (70, 70, 70), 2)
        cv2.line(self.rgb, (80, 305), (920, 305), (70, 70, 70), 2)
        self.assertFalse(same_stroke(contact(300.), contact(305.), self.rgb))

    def test_disagreeing_slopes_are_not_one_stroke(self):
        cv2.line(self.rgb, (80, 300), (920, 300), (70, 70, 70), 2)
        self.assertFalse(same_stroke(contact(300.), contact(303., slope=0.12), self.rgb))

    def test_distant_contacts_are_not_one_stroke(self):
        cv2.line(self.rgb, (80, 300), (920, 300), (70, 70, 70), 2)
        cv2.line(self.rgb, (80, 312), (920, 312), (70, 70, 70), 2)
        self.assertFalse(same_stroke(contact(300.), contact(312.), self.rgb))


class RejectLogTests(unittest.TestCase):
    def test_discarded_segments_are_recorded_with_a_reason(self):
        rgb = np.full((700, 1000, 3), 255, np.uint8)
        # 60 px is under the 80 px horizontal span limit of the LSD detector.
        cv2.line(rgb, (460, 300), (520, 300), (70, 70, 70), 2)
        rejected = []
        find_contacts_lsd(rgb, [[500., 100.], [500., 600.]], [0, 0, 1000, 700],
                          rejected=rejected)
        self.assertTrue(rejected, 'a segment below the span limit must be logged')
        self.assertTrue(all('reason' in item for item in rejected))
        self.assertIn('too_short', {item['reason'] for item in rejected})

    def test_hybrid_passes_the_reject_log_through(self):
        rgb = np.full((700, 1000, 3), 255, np.uint8)
        cv2.line(rgb, (460, 300), (520, 300), (70, 70, 70), 2)
        rejected = []
        find_contacts_hybrid(rgb, [[500., 100.], [500., 600.]], [0, 0, 1000, 700],
                             rejected=rejected)
        self.assertTrue(all('reason' in item for item in rejected))


class ContactTracingTests(unittest.TestCase):

    def test_hybrid_merges_duplicate_strokes_and_retains_faint_boundary(self):
        rgb=np.full((700,1000,3),255,np.uint8)
        cv2.line(rgb,(80,250),(920,250),(70,70,70),2)
        cv2.line(rgb,(80,450),(920,450),(235,235,235),2)
        contacts=find_contacts_hybrid(rgb,[[500.,100.],[500.,600.]],[0,0,1000,700])
        selected=[c for c in contacts if c['selected_for_layers']]
        self.assertEqual(len([c for c in selected if abs(c['point_px'][1]-250)<5]),1)
        faint=[c for c in selected if abs(c['point_px'][1]-450)<5]
        self.assertEqual(len(faint),1)
        self.assertIn('lsd',faint[0]['detectors'])

    def test_weak_gray_boundary_survives_without_blue_water(self):
        rgb=np.full((700,1000,3),255,np.uint8)
        cv2.line(rgb,(80,250),(920,250),(235,235,235),2)
        cv2.line(rgb,(80,350),(920,350),(0,130,220),3)
        cv2.line(rgb,(80,410),(920,490),(170,170,170),2)
        contacts=find_contacts_lsd(rgb,[[500.,100.],[500.,600.]],[0,0,1000,700])
        ys=[c['point_px'][1] for c in contacts]
        self.assertTrue(any(abs(y-250)<4 for y in ys),ys)
        self.assertTrue(any(abs(y-450)<4 for y in ys),ys)
        self.assertFalse(any(abs(y-350)<8 for y in ys),ys)

    def test_tilted_axis_intersects_sloping_boundary(self):
        rgb=np.full((700,1000,3),255,np.uint8)
        cv2.line(rgb,(80,280),(920,448),(180,180,180),2)
        axis=[[490.,100.],[530.,600.]]
        contacts=find_contacts_lsd(rgb,axis,[0,0,1000,700])
        # y=264+.2*x and x=482+.08*y => y=360.4/.984.
        expected=360.4/.984
        hit=min(contacts,key=lambda c:abs(c['point_px'][1]-expected))
        self.assertAlmostEqual(hit['point_px'][1],expected,delta=4)
        x,y=hit['point_px']
        self.assertAlmostEqual(x,482+.08*y,places=6)

    def test_blank_and_short_texture_marks_do_not_form_layers(self):
        rgb=np.full((700,1000,3),255,np.uint8)
        self.assertEqual(find_contacts_lsd(rgb,[[500.,100.],[500.,600.]],[0,0,1000,700]),[])
        for x in range(100,900,70):
            for y in range(150,550,50):
                cv2.line(rgb,(x,y),(x+22,y),(160,160,160),1)
        self.assertEqual(find_contacts_lsd(rgb,[[500.,100.],[500.,600.]],[0,0,1000,700]),[])

    def test_rejected_lsd_candidate_cannot_become_an_interval(self):
        well={'id':'w','image_id':'im','axis':[[500.,100.],[500.,600.]],
              'collar_elevation_m':{'value':100.},'total_depth_m':{'value':50.}}
        contacts=[{'point_px':[500.,250.],'selected_for_layers':False}]
        layers=build_layers(well,contacts,{'vertical_m_per_px':.1,'vertical_offset_m':110},True)
        self.assertEqual(len(layers),1)


if __name__=='__main__':
    unittest.main()
