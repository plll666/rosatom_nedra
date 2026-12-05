"""Shared-profile lines must survive shaft occlusion without merging thin beds."""
import unittest

import cv2
import numpy as np

from .profile_contacts import find_profile_chains, intersect_profile_chains, merge_profile_contacts


class ProfileContactsTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((650,1000,3),255,np.uint8)
        self.well={'axis':[[500.,100.],[500.,600.]]}
        self.roi=[0,0,1000,650]

    def test_profile_line_crosses_masked_shaft(self):
        cv2.line(self.rgb,(80,300),(920,300),(90,90,90),2)
        cv2.line(self.rgb,(500,100),(500,600),(30,30,30),2)
        chains,_=find_profile_chains(self.rgb,self.roi,[self.well],{'candidates':[]})
        contacts=intersect_profile_chains(self.well,chains)
        self.assertTrue(any(abs(c['point_px'][1]-300)<3 for c in contacts))
        self.assertTrue(all(c['segments'] for c in contacts))
        self.assertTrue(all(s['side'] in ('L','R') for c in contacts for s in c['segments']))

    def test_blank_profile_does_not_invent_boundaries(self):
        chains,_=find_profile_chains(self.rgb,self.roi,[self.well],{'candidates':[]})
        self.assertEqual(chains,[])

    def test_colored_curve_is_not_a_neutral_contact(self):
        cv2.line(self.rgb,(80,300),(920,300),(0,130,220),3)
        chains,_=find_profile_chains(self.rgb,self.roi,[self.well],{'candidates':[]})
        self.assertEqual(intersect_profile_chains(self.well,chains),[])

    def test_merge_preserves_two_contacts_five_pixels_apart(self):
        cv2.line(self.rgb,(80,300),(920,300),(70,70,70),1)
        cv2.line(self.rgb,(80,305),(920,305),(70,70,70),1)
        cv2.line(self.rgb,(500,100),(500,600),(30,30,30),2)
        def contact(y):
            return dict(point_px=[500.,y],selected_for_layers=True,chain_id='test',
                        segments=[dict(segment=[[80.,y],[920.,y]],length_px=840.)])
        merged=merge_profile_contacts(self.rgb,[contact(300.)],[contact(305.)])
        self.assertEqual(len(merged),2)

    def test_duplicate_graph_contact_is_logged(self):
        original=dict(point_px=[500.,300.],selected_for_layers=True)
        added=dict(point_px=[500.,301.],selected_for_layers=True,chain_id='same')
        rejected=[]
        self.assertEqual(merge_profile_contacts(self.rgb,[original],[added],rejected),[original])
        self.assertEqual(rejected[0]['reason'],'duplicate_profile_stroke')


if __name__=='__main__':
    unittest.main()
