"""Closed zones, open curves and disjoint intersections."""
import unittest
import cv2
import numpy as np

from .ore import (detect_ore_zones, intersect_zone, build_ore_intervals,
                  parse_ore_label, grade_for_content, build_ore_label_interval)


class OreTests(unittest.TestCase):
    def test_open_geophysical_curve_does_not_become_ore(self):
        image=np.full((600,1000,3),255,np.uint8)
        cv2.line(image,(100,300),(900,300),(220,30,30),3)
        self.assertEqual(detect_ore_zones(image,[0,0,1000,600],{'red':'gte_0_01_percent'}),[])

    def test_explicit_color_legend_and_well_intersection(self):
        image=np.full((600,1000,3),255,np.uint8)
        cv2.ellipse(image,(500,300),(200,25),0,0,360,(220,30,30),2)
        zones=detect_ore_zones(image,[0,0,1000,600],{'red':'gte_0_01_percent'})
        self.assertEqual(len(zones),1)
        well={'id':'w','image_id':'im','axis':[[500.,100.],[500.,500.]],
              'collar_elevation_m':{'value':100.}}
        intervals=build_ore_intervals(well,zones,{'vertical_m_per_px':.1})
        self.assertEqual(len(intervals),1)
        self.assertEqual(intervals[0]['grade_class']['value'],'gte_0_01_percent')
        self.assertEqual(intervals[0]['grade_class']['status'],'needs_review')
        self.assertLess(intervals[0]['top_depth_m']['value'],intervals[0]['bottom_depth_m']['value'])
        well['axis']=[[50.,100.],[50.,500.]]
        self.assertEqual(intersect_zone(zones[0],well),[])

    def test_no_legend_does_not_infer_a_color_grade(self):
        image=np.full((600,1000,3),255,np.uint8)
        cv2.ellipse(image,(500,300),(200,25),0,0,360,(220,30,30),2)
        self.assertEqual(detect_ore_zones(image,[0,0,1000,600],{}),[])

    def test_unclassified_contour_keeps_grade_missing(self):
        image=np.full((600,1000,3),255,np.uint8)
        cv2.ellipse(image,(500,300),(200,25),0,0,360,(220,30,30),2)
        zones=detect_ore_zones(image,[0,0,1000,600],{'red':None})
        well={'id':'w','image_id':'im','axis':[[500.,100.],[500.,500.]],
              'collar_elevation_m':{'value':100.}}
        intervals=build_ore_intervals(well,zones,{'vertical_m_per_px':.1})
        self.assertEqual(len(intervals),1)
        self.assertIsNone(intervals[0]['grade_class']['value'])
        self.assertEqual(intervals[0]['grade_class']['status'],'missing')


class OreLabelTests(unittest.TestCase):
    """Signed 5-parameter labels: parse, validate, build the interval."""

    def test_valid_label_parses_all_five_parameters(self):
        label = parse_ore_label('89.25-90.45-1.20-0.015-0.0183')
        self.assertIsNotNone(label)
        self.assertEqual(label['top_depth_m'], 89.25)
        self.assertEqual(label['bottom_depth_m'], 90.45)
        self.assertEqual(label['thickness_m'], 1.20)
        self.assertEqual(label['content_percent'], 0.015)
        self.assertEqual(label['mc'], 0.0183)
        self.assertTrue(label['thickness_consistent'])

    def test_comma_decimals_and_spaces_are_accepted(self):
        label = parse_ore_label('65,65 - 66,25 - 0,60 - 0,008 - 0,0045')
        self.assertIsNotNone(label)
        self.assertEqual(label['top_depth_m'], 65.65)
        self.assertEqual(label['content_percent'], 0.008)

    def test_text_without_exactly_five_numbers_is_not_a_label(self):
        self.assertIsNone(parse_ore_label('101.1'))
        self.assertIsNone(parse_ore_label('89.25-90.45-1.20'))
        self.assertIsNone(parse_ore_label('Найдено 5矿物 в районе'))

    def test_reversed_or_negative_depths_are_rejected(self):
        self.assertIsNone(parse_ore_label('90.45-89.25-1.20-0.015-0.0183'))

    def test_thickness_mismatch_flags_the_label(self):
        label = parse_ore_label('68.15-71.95-9.9-0.01-0.0361')
        self.assertIsNotNone(label)
        self.assertFalse(label['thickness_consistent'])

    def test_grade_follows_boundary_content(self):
        self.assertEqual(grade_for_content(0.015), 'gte_0_01_percent')
        self.assertEqual(grade_for_content(0.01), 'gte_0_01_percent')
        self.assertEqual(grade_for_content(0.008), 'lt_0_01_percent')

    def test_label_interval_carries_read_depths_and_raw_text(self):
        well = {'id': 'w', 'image_id': 'im', 'axis': [[500., 100.], [500., 500.]],
                'collar_elevation_m': {'value': 100.}}
        record = {'text': '89.25-90.45-1.20-0.015-0.0183',
                  'bbox': [400., 600., 700., 630.], 'score': 0.99}
        label = parse_ore_label(record['text'])
        interval = build_ore_label_interval(well, label, record,
                                            {'vertical_m_per_px': 0.1})
        self.assertEqual(interval['top_depth_m']['value'], 89.25)
        self.assertEqual(interval['bottom_depth_m']['value'], 90.45)
        self.assertEqual(interval['top_elevation_m']['value'], 100. - 89.25)
        self.assertFalse(interval['top_depth_m']['editable'])
        self.assertEqual(interval['top_depth_m']['evidence'][0]['raw_text'],
                         record['text'])
        self.assertEqual(interval['top_depth_m']['evidence'][0]['method'],
                         'rapidocr_ore_label')
        # y = collar_y + depth / scale
        self.assertAlmostEqual(interval['top_point_px'][1], 100. + 892.5)
        self.assertEqual(interval['grade_class']['value'], 'gte_0_01_percent')

    def test_label_interval_without_scale_keeps_null_points(self):
        well = {'id': 'w', 'image_id': 'im', 'axis': [[500., 100.], [500., 500.]],
                'collar_elevation_m': {'value': 100.}}
        record = {'text': '65.65-66.25-0.60-0.008-0.0045',
                  'bbox': [400., 600., 700., 630.], 'score': 0.99}
        interval = build_ore_label_interval(well, parse_ore_label(record['text']),
                                            record, {})
        self.assertIsNone(interval['top_point_px'])
        self.assertEqual(interval['top_depth_m']['value'], 65.65)
        self.assertEqual(interval['grade_class']['value'], 'lt_0_01_percent')


if __name__=='__main__':unittest.main()
