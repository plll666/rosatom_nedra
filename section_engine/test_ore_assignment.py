import unittest

from .ore_assignment import assign_ore_labels


def well(number,x,depth=100):
    return {'id':str(number),'number':{'value':str(number)},'axis':[[x,100],[x,900]],'total_depth_m':{'value':depth}}


def record(x,top=20,bottom=21):
    return {'text':f'{top}-{bottom}-{bottom-top}-0.015-0.015','bbox':[x-90,950,x+90,970],'score':.9}


class OreAssignmentTests(unittest.TestCase):
    def test_overlapping_windows_do_not_duplicate_label(self):
        r=record(500)
        assigned,d=assign_ore_labels([well(1001,500),well(1002,700)],[r,dict(r)])
        self.assertEqual(len(assigned['1001']),1)
        self.assertEqual(assigned['1002'],[])
        self.assertEqual(d['accepted_labels'],1)

    def test_equidistant_label_is_not_assigned_arbitrarily(self):
        assigned,d=assign_ore_labels([well(1001,450),well(1002,550)],[record(500)])
        self.assertFalse(any(assigned.values()))
        self.assertEqual(d['rejected'][0]['reason'],'ambiguous_spatial_owner')

    def test_explicit_number_caption_overrides_nearest_axis(self):
        caption={'text':'1002','bbox':[480,920,520,940],'score':.9}
        assigned,_=assign_ore_labels([well(1001,500),well(1002,620)],[record(500),caption])
        self.assertEqual(len(assigned['1002']),1)
        self.assertFalse(assigned['1001'])

    def test_invalid_depth_is_not_redirected_to_deeper_neighbour(self):
        assigned,d=assign_ore_labels([well(1001,500,10),well(1002,620,100)],[record(500)])
        self.assertFalse(any(assigned.values()))
        self.assertEqual(d['rejected'][0]['reason'],'outside_known_well_depth')

    def test_conflicting_ocr_at_same_location_abstains(self):
        first=record(500);second={**first,'text':'20-21-1-0.15-0.015'}
        assigned,d=assign_ore_labels([well(1001,500)],[first,second])
        self.assertFalse(assigned['1001'])
        self.assertEqual(d['rejected'][0]['reason'],'conflicting_ocr_readings')

    def test_multiple_disjoint_intervals_belong_to_one_well(self):
        second=record(500,40,42);second['bbox']=[410,990,590,1010]
        assigned,_=assign_ore_labels([well(1001,500)],[record(500),second])
        self.assertEqual(len(assigned['1001']),2)

    def test_overlapping_intervals_are_flagged(self):
        second=record(500,20.5,22);second['bbox']=[410,990,590,1010]
        assigned,d=assign_ore_labels([well(1001,500)],[record(500),second])
        self.assertFalse(assigned['1001'])
        self.assertTrue(all(r['reason']=='overlapping_label_intervals' for r in d['rejected']))


if __name__=='__main__':unittest.main()
