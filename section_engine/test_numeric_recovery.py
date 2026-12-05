import unittest
import numpy as np
from .numeric_recovery import recover_depth_records


class Reader:
    def __init__(self,text):self.text=text
    def __call__(self,image,**kwargs):
        return [([[3,3],[50,3],[50,25],[3,25]],self.text,.95)],None


class NumericRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((200,400,3),255,np.uint8)
        self.record={'text':'X168.0','bbox':[100,80,220,110],'score':.9}

    def test_decoration_requires_confirming_numeric_recrop(self):
        out=recover_depth_records(Reader('168.0'),self.rgb,[self.record])
        self.assertEqual(len(out),1)
        self.assertEqual(out[0]['source_text'],'X168.0')
        self.assertEqual(out[0]['text'],'168.0')

    def test_different_second_reading_is_not_accepted(self):
        self.assertEqual(recover_depth_records(Reader('168.8'),self.rgb,[self.record]),[])

    def test_missing_decimal_is_not_guessed(self):
        self.assertEqual(recover_depth_records(Reader('168.0'),self.rgb,[{**self.record,'text':'1680'}]),[])


if __name__=='__main__':unittest.main()
