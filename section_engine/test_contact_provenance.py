import unittest
import cv2
import numpy as np

from .contact_provenance import filter_colored_contacts


class ContactProvenanceTests(unittest.TestCase):
    def setUp(self):self.rgb=np.full((200,500,3),255,np.uint8)

    def contact(self,y=100):
        return dict(point_px=[250.,float(y)],selected_for_layers=True,
                    segments=[dict(segment=[[30.,float(y)],[470.,float(y)]])])

    def test_pale_green_curve_is_rejected_despite_chroma_below_65(self):
        cv2.line(self.rgb,(30,100),(470,100),(140,190,146),1)
        c=self.contact();rejected=[]
        filter_colored_contacts(self.rgb,[c],rejected)
        self.assertFalse(c['selected_for_layers'])
        self.assertEqual(rejected[0]['reason'],'colored_curve_support')

    def test_dark_neutral_contact_crossing_color_on_axis_survives(self):
        cv2.line(self.rgb,(30,60),(470,140),(140,190,146),2)
        cv2.line(self.rgb,(30,100),(470,100),(70,70,70),1)
        c=self.contact();filter_colored_contacts(self.rgb,[c])
        self.assertTrue(c['selected_for_layers'])

    def test_faint_gray_and_small_color_cast_survive(self):
        self.rgb[:]=(249,247,245)
        cv2.line(self.rgb,(30,100),(470,100),(228,226,224),1)
        c=self.contact();filter_colored_contacts(self.rgb,[c])
        self.assertTrue(c['selected_for_layers'])

    def test_independent_neutral_support_protects_contact(self):
        cv2.line(self.rgb,(30,100),(220,100),(140,190,146),1)
        cv2.line(self.rgb,(280,100),(470,100),(80,80,80),1)
        c=self.contact();c['segments']=[dict(segment=[[30.,100.],[220.,100.]]),dict(segment=[[280.,100.],[470.,100.]])]
        filter_colored_contacts(self.rgb,[c])
        self.assertTrue(c['selected_for_layers'])

    def test_unknown_or_blank_evidence_does_not_reject(self):
        c=self.contact();filter_colored_contacts(self.rgb,[c])
        self.assertTrue(c['selected_for_layers'])


if __name__=='__main__':unittest.main()
