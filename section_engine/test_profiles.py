import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from .profiles import (_merge_overlapping_proposals, _propose_profile_rois,
                       detect_image_panels, extract_document, propose_profile_rois)


class ProfileTests(unittest.TestCase):
    def test_overlapping_shaft_groups_keep_headers_and_bottoms(self):
        # The lower fragment can rank first because it contains more table
        # columns. Dropping the upper group loses the real well captions.
        lower = {'bbox': [500, 900, 6000, 2900], 'axis_columns': 3,
                 'segments': [[1000, 1200, 2500], [2200, 1300, 2600], [4200, 1400, 2800]]}
        upper = {'bbox': [500, 80, 6000, 1700], 'axis_columns': 2,
                 'segments': [[1000, 330, 1500], [2200, 330, 1500]]}
        merged, diagnostics = _merge_overlapping_proposals([lower, upper])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]['bbox'], [500, 80, 6000, 2900])
        self.assertEqual(merged[0]['axis_columns'], 3)
        self.assertEqual(len(merged[0]['segments']), 5)
        self.assertEqual(lower['bbox'][1], 900)  # input proposals stay unchanged
        self.assertEqual(diagnostics[0]['reason'], 'merged_overlapping_axis_proposal')

    def test_transitive_shared_shafts_merge_without_joining_stacked_profile(self):
        proposals = [
            {'bbox': [0, 0, 800, 600], 'axis_columns': 1, 'segments': [[300, 100, 500]]},
            {'bbox': [0, 700, 800, 1300], 'axis_columns': 1, 'segments': [[300, 800, 1200]]},
            {'bbox': [0, 300, 800, 1000], 'axis_columns': 1, 'segments': [[300, 350, 950]]},
            {'bbox': [0, 1500, 800, 2100], 'axis_columns': 1, 'segments': [[300, 1600, 2000]]},
        ]
        merged, _ = _merge_overlapping_proposals(proposals)
        self.assertEqual(len(merged), 2)
        self.assertEqual(sorted(p['bbox'] for p in merged),
                         [[0, 0, 800, 1300], [0, 1500, 800, 2100]])

    def test_two_stacked_profiles_stay_separate(self):
        image=np.full((1800,2000,3),255,np.uint8)
        for top,bottom in [(200,650),(1050,1550)]:
            for x in (500,1000,1500):cv2.line(image,(x,top),(x,bottom),(0,0,0),3)
        proposals=propose_profile_rois(image)
        self.assertEqual(len(proposals),2)
        self.assertTrue(all(p['axis_columns']==3 for p in proposals))
        self.assertTrue(all(p['requires_review'] for p in proposals))

    def test_blank_page_and_outer_frame_do_not_propose_profiles(self):
        image=np.full((1200,1600,3),255,np.uint8)
        self.assertEqual(propose_profile_rois(image),[])
        cv2.rectangle(image,(5,5),(1595,1195),(0,0,0),3)
        self.assertEqual(propose_profile_rois(image),[])

    def test_regular_table_grid_is_rejected_but_stacked_profiles_remain(self):
        image=np.full((2400,2800,3),255,np.uint8)
        for top,bottom in [(250,800),(950,1250)]:
            for x in (500,1200,1900):cv2.line(image,(x,top),(x,bottom),(0,0,0),3)
        for x in range(120,2700,150):cv2.line(image,(x,1450),(x,2200),(0,0,0),3)
        for y in range(1450,2201,18):cv2.line(image,(120,y),(2670,y),(0,0,0),2)
        proposals,rejected=_propose_profile_rois(image)
        self.assertEqual(len(proposals),2)
        self.assertTrue(all(p['axis_columns']==3 for p in proposals))
        self.assertTrue(any(item['reason']=='table_dominated_vertical_cluster' for item in rejected))

    def test_only_near_black_full_width_frame_splits_panels(self):
        image=np.full((1800,2000,3),255,np.uint8)
        cv2.line(image,(0,900),(1999,900),(0,0,0),4)
        panels=detect_image_panels(image)
        self.assertEqual(len(panels),2)
        self.assertTrue(all(panel[0]==0 and panel[2]==2000 for panel in panels))
        self.assertTrue(all(panel[3]-panel[1]>=200 for panel in panels))
        partial=image.copy()
        partial[895:906]=255
        cv2.line(partial,(0,900),(1800,900),(0,0,0),4)
        self.assertEqual(len(detect_image_panels(partial)),1)

    def test_known_images_keep_primary_geometric_profiles(self):
        root=Path(__file__).resolve().parents[1]
        assets=[
            ('docs/Росатом/Разрез_1.jpg',6),
            ('.local/experiments/validation/images/page25-000.jpg',4),
            ('.local/experiments/validation/images/page56-000.jpg',6),
        ]
        missing=[rel for rel,_ in assets if not (root/rel).exists()]
        if missing:self.skipTest(f'local image fixtures unavailable: {missing}')
        for rel,min_axes in assets:
            bgr=cv2.imread(str(root/rel)); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            self.assertEqual(len(detect_image_panels(rgb)),1,rel)
            proposals=propose_profile_rois(rgb)
            self.assertTrue(any(p['axis_columns']>=min_axes for p in proposals),rel)

    def test_new_page_discards_table_dominated_groups_and_keeps_chart_axes(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'.local/experiments/quality_pass/unseen/folder2-02.jpg'
        if not path.exists():self.skipTest('local new-page fixture unavailable')
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        proposals,rejected=_propose_profile_rois(rgb)
        table_groups=[item for item in rejected if item['reason']=='table_dominated_vertical_cluster']
        self.assertEqual(len(table_groups),3)
        self.assertTrue(all(item['table_rule_ratio']>=.6 for item in table_groups))
        mixed=[item for item in table_groups if any(abs(s[0]-5614)<100
                for s in item['residual_seeds'])]
        self.assertEqual(len(mixed),1)
        self.assertTrue(any(abs(s[0]-5614)<100 for s in mixed[0]['residual_seeds']))
        self.assertTrue(any(abs(s[0]-5974)<100 for s in mixed[0]['residual_seeds']))
        self.assertEqual(len(detect_image_panels(rgb)),2)
        self.assertEqual(len(proposals),2)
        self.assertEqual([proposal['axis_columns'] for proposal in proposals],[2,4])
        self.assertEqual([proposal['panel_index'] for proposal in proposals],[0,1])
        self.assertEqual(proposals[0]['panel_bbox'],[0,0,rgb.shape[1],2823])
        self.assertEqual(proposals[1]['panel_bbox'],[0,2823,rgb.shape[1],rgb.shape[0]])
        axes=sorted(s[0] for proposal in proposals for s in proposal['segments'])
        expected=[443,5761,798,2659,4077,5897]
        for x in expected:
            self.assertLessEqual(min(abs(candidate-x) for candidate in axes),130,
                                 f'expected visual shaft near x={x}, candidates={axes}')
        self.assertTrue(any(proposal['axis_columns']>=4 for proposal in proposals))
        self.assertTrue(any(proposal['axis_columns']>=2 for proposal in proposals))
    def test_empty_and_non_rgb_inputs_are_reported_without_cv_errors(self):
        for image in (np.empty((0, 0, 3), np.uint8), np.zeros((30, 30), np.uint8)):
            result, diagnostics = extract_document(image, object())
            self.assertEqual(result['wells'], [])
            self.assertEqual(result['issues'][0]['code'], 'INVALID_IMAGE')
            self.assertEqual(diagnostics[0]['reason'], 'invalid_or_empty_image')

    def test_multi_profile_remapping_and_axis_dedup_ignore_ocr_number(self):
        image=np.full((1200,1600,3),255,np.uint8)
        top_panel=[0,0,1600,600]; bottom_panel=[0,600,1600,1200]
        proposals=[{'bbox':[0,0,800,500],'axis_columns':1,'panel_bbox':top_panel},
                   {'bbox':[100,0,900,500],'axis_columns':1,'panel_bbox':top_panel},
                   {'bbox':[800,600,1600,1100],'axis_columns':1,'panel_bbox':bottom_panel}]
        calls=[]
        published=[]
        def fake_extract(rgb, roi, engine, **options):
            calls.append((roi,options))
            top=100 if len(calls)<3 else 700
            number='1001' if len(calls)==1 else ('1002' if len(calls)==2 else '1001')
            result={'id':'result-1','profiles':[{'id':'profile-1','name':'Разрез','roi_bbox':roi}],
                    'calibrations':[{'id':'cal-1','profile_id':'profile-1'}],
                    'wells':[{'id':'well-1','profile_id':'profile-1','number':{'id':'number-1','value':number},
                              'axis':[[200,top],[200,top+300]]}],
                    'issues':[{'id':'issue-1','target_id':'well-1'}]}
            detail=[{'well_id':'well-1','refined_axis':[[200,top],[200,top+300]]}]
            options['on_well'](result)
            return result,detail
        with patch('section_engine.profiles._propose_profile_rois', return_value=(proposals, [])), \
             patch('section_engine.pipeline.extract', side_effect=fake_extract):
            result, diagnostics=extract_document(image, object(), token='forwarded', on_well=published.append)

        self.assertEqual(len(calls),3)
        self.assertEqual(calls[0][1]['ruler_panel_bbox'],top_panel)
        self.assertEqual(calls[2][1]['ruler_panel_bbox'],bottom_panel)
        self.assertIs(calls[0][1]['document_cache'],calls[1][1]['document_cache'])
        self.assertIs(calls[1][1]['document_cache'],calls[2][1]['document_cache'])
        self.assertEqual(calls[0][1]['token'],'forwarded')
        self.assertEqual(len(result['profiles']),2)
        self.assertEqual([p['name'] for p in result['profiles']],['Разрез 1','Разрез 2'])
        self.assertEqual(len(result['wells']),2)  # Same axis, different OCR ID: keep only first.
        self.assertEqual(len(published),2)
        self.assertEqual([p['wells'][0]['axis'] for p in published], [w['axis'] for w in result['wells']])
        self.assertEqual(published[0]['wells'][0]['profile_id'], published[0]['profiles'][0]['id'])
        self.assertNotEqual(published[0]['wells'][0]['id'], published[1]['wells'][0]['id'])
        self.assertEqual([w['number']['value'] for w in result['wells']],['1001','1001'])
        ids=[]
        for node in [result]:
            def visit(value):
                if isinstance(value,dict):
                    if isinstance(value.get('id'),str): ids.append(value['id'])
                    for child in value.values(): visit(child)
                elif isinstance(value,list):
                    for child in value: visit(child)
            visit(node)
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(result['calibrations'][1]['profile_id'],result['profiles'][1]['id'])
        self.assertIn(result['wells'][1]['id'],[i['target_id'] for i in result['issues']])
        self.assertTrue(any(d.get('reason')=='no_unique_ocr_confirmed_wells' for d in diagnostics))
        refined=[d for d in diagnostics if 'refined_axis' in d]
        self.assertEqual(refined[1]['profile_id'],result['profiles'][1]['id'])

    def test_dense_proposal_and_roi_failure_are_reported_without_stopping_next_roi(self):
        image=np.full((1200,1600,3),255,np.uint8)
        proposals=[{'bbox':[0,0,1600,1200],'axis_columns':25},
                   {'bbox':[0,0,800,500],'axis_columns':1},
                   {'bbox':[800,600,1600,1100],'axis_columns':1}]
        good={'id':'result-1','profiles':[{'id':'profile-1'}], 'calibrations':[],
              'wells':[{'id':'well-1','profile_id':'profile-1','axis':[[300,700],[300,1000]]}],
              'issues':[]}
        with patch('section_engine.profiles._propose_profile_rois', return_value=(proposals, [])), \
             patch('section_engine.pipeline.extract', side_effect=[RuntimeError('broken roi'),(good,[])]) as mocked:
            result,diagnostics=extract_document(image, object())
        self.assertEqual(mocked.call_count,2)
        self.assertEqual(len(result['wells']),1)
        self.assertEqual([d['reason'] for d in diagnostics if not d.get('accepted')],
                         ['too_many_axis_columns','extraction_error'])


if __name__=='__main__':unittest.main()
