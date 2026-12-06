"""Behaviour checks for contact semantics, interval order and missing values."""
import unittest
import cv2
import numpy as np

from .layers import find_contacts,build_layers,sample_layer_patches


class LayerTests(unittest.TestCase):
    def well(self):
        return {'id':'w','image_id':'img','axis':[[500.,100.],[500.,600.]],
                'collar_elevation_m':{'value':100.},'total_depth_m':{'value':50.}}

    def test_black_contacts_found_but_blue_water_not_a_contact(self):
        rgb=np.full((700,1000,3),255,np.uint8)
        cv2.line(rgb,(100,250),(900,250),(70,70,70),2)
        cv2.line(rgb,(100,300),(900,300),(0,130,220),3)
        cv2.line(rgb,(100,410),(900,490),(70,70,70),2)
        contacts=find_contacts(rgb,self.well()['axis'],[0,0,1000,700])
        ys=[c['point_px'][1] for c in contacts]
        self.assertTrue(any(abs(y-250)<4 for y in ys),ys)
        self.assertTrue(any(abs(y-450)<4 for y in ys),ys)
        self.assertFalse(any(abs(y-300)<6 for y in ys),ys)
        self.assertTrue(all(c['requires_review'] for c in contacts))

    def test_missing_endpoints_do_not_invent_a_complete_column(self):
        self.assertEqual(build_layers(self.well(),[],{},False),[])

    def test_shared_contacts_zero_depth_and_labelled_bottom(self):
        well=self.well()
        contacts=[{'point_px':[500.,250.]},{'point_px':[500.,450.]}]
        layers=build_layers(well,contacts,{'vertical_m_per_px':.1,'vertical_offset_m':110},True)
        self.assertEqual(len(layers),3)
        self.assertEqual(layers[0]['top_depth_m']['value'],0.)
        self.assertEqual(layers[0]['bottom_elevation_m']['value'],85.)
        self.assertEqual(layers[-1]['bottom_depth_m']['value'],50.)
        self.assertEqual(layers[0]['bottom_point_px'],layers[1]['top_point_px'])
        self.assertIsNone(layers[0]['lithology_description']['value'])

    def test_unknown_scale_leaves_contact_elevations_missing(self):
        layers=build_layers(self.well(),[{'point_px':[500.,250.]}],{},True)
        self.assertIsNone(layers[0]['bottom_elevation_m']['value'])
        self.assertEqual(layers[-1]['bottom_elevation_m']['value'],50.)

    def test_thin_interval_is_not_filled_with_other_layers_texture(self):
        rgb=np.full((700,1000,3),255,np.uint8)
        layer={'top_point_px':[500.,200.],'bottom_point_px':[500.,220.]}
        self.assertEqual(sample_layer_patches(rgb,self.well(),layer),[])



class ReferenceLineTests(unittest.TestCase):
    def test_long_contact_needs_elevation_annotation_to_be_excluded(self):
        from .layers import find_reference_lines
        image=np.full((300,1000,3),255,np.uint8)
        cv2.line(image,(50,150),(950,150),(150,150,150),2)
        for x in (250,500,750):
            cv2.line(image,(x,50),(x,250),(240,20,20),8)
        roi=[0,0,1000,300]
        self.assertEqual(find_reference_lines(image,roi,[]),[])
        self.assertEqual(find_reference_lines(image,roi,[{'text':'Пески','bbox':[0,120,100,149]}]),[])
        for text in ('Fop.1100m','rop.1100m','Гор. 950 м'):
            with self.subTest(text=text):
                label={'text':text,'bbox':[0,120,100,149]}
                lines=find_reference_lines(image,roi,[label])
                self.assertEqual(len(lines),1)
                self.assertAlmostEqual(lines[0]['y_px'],150,delta=1)
                self.assertEqual(find_reference_lines(np.full_like(image,255),roi,[label]),[])
                self.assertEqual(find_reference_lines(image,roi,[dict(label,bbox=[0,10,100,39])]),[])

if __name__=='__main__':unittest.main()
