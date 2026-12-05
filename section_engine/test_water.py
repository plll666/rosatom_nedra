"""Check missing observations and zero preservation without OCR models."""
import unittest
import numpy as np

from .water import read_water


class FakeEngine:
    def __init__(self, texts):
        self.texts=texts

    def __call__(self, image, **kwargs):
        return [([[220,110],[250,110],[250,130],[220,130]],text,.9)
                for text in self.texts],None


class WaterTests(unittest.TestCase):
    def image(self):
        image=np.full((500,600,3),255,dtype=np.uint8)
        image[150:180,330:345]=[0,100,255]
        return image

    def test_zero_is_a_valid_observation(self):
        record,value,_=read_water(FakeEngine(['0.0']),self.image(),300,200,450,50)
        self.assertEqual(value,0.)
        self.assertIsNotNone(record)

    def test_different_observations_are_not_silently_selected(self):
        record,value,records=read_water(FakeEngine(['8.0','9.0']),self.image(),300,200,450,50)
        self.assertIsNone(value)
        self.assertIsNone(record)
        self.assertEqual(len(records),2)

    def test_white_image_has_no_water_observation(self):
        image=np.full((500,600,3),255,dtype=np.uint8)
        self.assertEqual(read_water(FakeEngine(['0.0']),image,300,200,450,50),(None,None,[]))

    def test_neighbour_label_is_not_assigned_to_this_well(self):
        class TwoLabels:
            def __call__(self,image,**kwargs):
                # Crop begins x=195 for owner x=400: labels at x=245 and x=445.
                return [([[40,110],[60,110],[60,130],[40,130]],'8.0',.9),
                        ([[240,110],[260,110],[260,130],[240,130]],'9.0',.9)],None
        first=[[200,100],[200,450]];owner=[[400,100],[400,450]]
        record,value,records=read_water(TwoLabels(),self.image(),400,200,450,50,
            profile_axes=[first,owner],owner_axis=owner)
        self.assertEqual(value,9.)
        self.assertEqual(records[0]['ownership'],'other_well')


if __name__=='__main__':
    unittest.main()
