import cv2
import numpy as np

from .contact_duplicates import covered_source_evidence,suppress_redundant_contacts
from .contact_tracing import same_stroke


def segment(a,b):
    return dict(segment=[a,b],slope=(b[1]-a[1])/(b[0]-a[0]),length_px=float(np.linalg.norm(np.asarray(b)-a)))


def setup():
    image=np.full((650,1000,3),255,np.uint8)
    well=dict(axis=[[500.,50.],[500.,600.]])
    keeper=dict(point_px=[500.,300.],selected_for_layers=True,used_for_layers=True,support='bilateral',
                segments=[segment([100.,300.],[450.,300.]),segment([550.,300.],[950.,300.])])
    candidate=dict(point_px=[500.,303.],selected_for_layers=True,used_for_layers=True,support='one_sided',
                   segments=[segment([120.,303.],[440.,303.])])
    return image,well,keeper,candidate


def test_opposite_edges_of_one_stroke_suppressed_without_moving_survivor():
    image,well,keeper,candidate=setup();cv2.line(image,(80,300),(950,300),(70,70,70),3)
    before=image.copy();actions=suppress_redundant_contacts(image,[keeper,candidate],[well])
    assert len(actions)==1 and keeper['point_px']==[500.,300.] and keeper['selected_for_layers']
    assert not candidate['selected_for_layers'] and candidate['point_px']==[500.,303.]
    np.testing.assert_array_equal(image,before)


def test_compare_observed_same_side_instead_of_longest_global_slope():
    image,well,keeper,candidate=setup()
    keeper['segments']=[segment([100.,268.],[450.,296.]),segment([550.,298.],[950.,282.])]
    candidate['segments']=[segment([120.,271.6],[440.,297.2])]
    for s in keeper['segments']:cv2.line(image,tuple(np.rint(s['segment'][0]).astype(int)),tuple(np.rint(s['segment'][1]).astype(int)),(80,80,80),2)
    assert not same_stroke(keeper,candidate,image)
    assert covered_source_evidence(image,candidate,keeper,[well])['covered']


def test_two_real_contacts_five_pixels_apart_are_preserved():
    image,well,keeper,candidate=setup();candidate['point_px'][1]=305.
    candidate['segments']=[segment([120.,305.],[440.,305.])]
    cv2.line(image,(80,300),(950,300),(70,70,70),1)
    cv2.line(image,(80,305),(950,305),(70,70,70),1)
    assert not suppress_redundant_contacts(image,[keeper,candidate],[well])
    assert candidate['selected_for_layers']


def test_shared_far_stroke_does_not_hide_local_fork():
    image,well,keeper,candidate=setup();candidate['point_px'][1]=305.
    candidate['segments']=[segment([120.,300.],[440.,300.])]
    cv2.line(image,(80,300),(950,300),(70,70,70),1)
    cv2.line(image,(430,305),(470,305),(70,70,70),1)
    cv2.line(image,(530,305),(570,305),(70,70,70),1)
    evidence=covered_source_evidence(image,candidate,keeper,[well])
    assert not evidence['covered'] and evidence['reason']=='distinct_near_strokes'


def test_blank_or_colored_raster_cannot_prove_duplicate():
    for color in [None,(130,190,140)]:
        image,well,keeper,candidate=setup()
        if color:cv2.line(image,(80,300),(950,300),color,3)
        assert not covered_source_evidence(image,candidate,keeper,[well])['covered']


def test_every_candidate_segment_must_have_coverage():
    image,well,keeper,candidate=setup();cv2.line(image,(80,300),(950,300),(70,70,70),3)
    candidate['supporting_segments']=[segment([600.,308.],[800.,310.])]
    assert not covered_source_evidence(image,candidate,keeper,[well])['covered']


def test_known_occlusion_is_not_shared_stroke_evidence():
    image,well,keeper,candidate=setup();cv2.line(image,(80,300),(950,300),(70,70,70),3)
    evidence=covered_source_evidence(image,candidate,keeper,[well],[[100,280,450,320]])
    assert not evidence['covered']
