import unittest
import cv2
import numpy as np
from .glyphs import prepare_glyphs,classify_glyph_patch


class GlyphTests(unittest.TestCase):
    def catalog(self,duplicate=False):
        gamma=np.zeros((45,45),np.uint8)
        cv2.line(gamma,(8,8),(32,8),255,2);cv2.line(gamma,(8,8),(8,36),255,2)
        cross=np.zeros((45,45),np.uint8)
        cv2.line(cross,(8,22),(36,22),255,2);cv2.line(cross,(22,8),(22,36),255,2)
        return prepare_glyphs({'classes':[{'class_id':'gamma','description':'Gamma','loaded_templates':[gamma]},
            {'class_id':'other','description':'Other','loaded_templates':[gamma if duplicate else cross]}]})

    def image(self):
        im=np.full((160,220,3),255,np.uint8)
        for x in (35,125):
            cv2.line(im,(x,30),(x+32,30),(90,90,90),2)
            cv2.line(im,(x,30),(x,68),(90,90,90),2)
        return im

    def test_scaled_glyphs_are_matched_to_legend(self):
        result=classify_glyph_patch(self.image(),self.catalog())
        self.assertEqual(result['class_id'],'gamma')
        self.assertEqual(result['status'],'ok')

    def test_faint_gray_glyph_is_not_discarded_by_dark_ink_threshold(self):
        image=self.image()
        image[np.any(image<255,axis=2)]=230
        result=classify_glyph_patch(image,self.catalog())
        self.assertEqual(result['class_id'],'gamma')

    def test_identical_symbols_with_different_names_abstain(self):
        result=classify_glyph_patch(self.image(),self.catalog(True))
        self.assertIsNone(result['class_id'])
        self.assertEqual(result['status'],'needs_review')

    def test_hidden_area_and_blank_image_do_not_receive_a_name(self):
        im=self.image()
        self.assertIsNone(classify_glyph_patch(im,self.catalog(),np.zeros(im.shape[:2],np.uint8))['class_id'])
        self.assertEqual(classify_glyph_patch(np.full_like(im,255),self.catalog())['status'],'unknown')

    def test_composite_class_requires_its_additional_symbol(self):
        catalog=self.catalog()
        gamma=catalog['classes'][0]['loaded_templates'][0]
        circle=np.zeros((45,45),np.uint8)
        cv2.circle(circle,(22,22),12,255,2)
        catalog=prepare_glyphs({'classes':[catalog['classes'][0],
            {'class_id':'gamma_circle','description':'Composite','loaded_templates':[gamma,circle]}]})
        result=classify_glyph_patch(self.image(),catalog)
        self.assertEqual(result['class_id'],'gamma')

    def test_mask_cutting_every_glyph_does_not_create_new_symbols(self):
        image=self.image();mask=np.ones(image.shape[:2],np.uint8)*255
        mask[43:48,:]=0
        result=classify_glyph_patch(image,self.catalog(),mask)
        self.assertIsNone(result['class_id'])


if __name__=='__main__':unittest.main()
