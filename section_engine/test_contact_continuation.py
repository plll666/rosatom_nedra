import cv2
import numpy as np

from .contact_continuation import filter_unsupported_extrapolations


def scene():
    rgb=np.full((380,800,3),255,np.uint8)
    well=dict(axis=[[400.,20.],[400.,350.]])
    contact=dict(point_px=[400.,200.],selected_for_layers=True,used_for_layers=True,
                 method='hybrid_contact_candidates',support='one_sided',
                 segments=[dict(side='R',slope=0.,length_px=150.,segment=[[550.,200.],[700.,200.]])])
    cv2.line(rgb,(550,200),(700,200),(80,80,80),1)
    return rgb,well,contact


def apply(rgb,well,contact,boxes=()):
    return filter_unsupported_extrapolations(rgb,well,[contact],[well],[0,0,800,380],boxes)


def test_empty_near_views_reject_distant_projection_without_changing_source_or_point():
    rgb,well,contact=scene();before=rgb.copy();point=list(contact['point_px'])
    assert len(apply(rgb,well,contact))==1 and not contact['selected_for_layers']
    assert contact['point_px']==point
    np.testing.assert_array_equal(rgb,before)


def test_real_contact_terminating_at_well_is_preserved():
    rgb,well,contact=scene();cv2.line(rgb,(400,200),(700,200),(100,100,100),1)
    assert not apply(rgb,well,contact) and contact['selected_for_layers']
    assert contact['continuation_evidence']['sides']['R']['continuation']


def test_curved_or_slightly_displaced_nearby_contour_is_preserved():
    for curved in [False,True]:
        rgb,well,contact=scene();xs=np.arange(400,550)
        ys=200+.0006*(xs-400)**2 if curved else np.full(len(xs),210.)
        points=np.column_stack([xs,np.rint(ys).astype(int)]).reshape(-1,1,2)
        cv2.polylines(rgb,[points],False,(90,90,90),1)
        assert not apply(rgb,well,contact)


def test_known_color_and_text_occlusion_cause_abstention():
    rgb,well,contact=scene();rgb[180:220,423:512]=(140,190,140)
    assert not apply(rgb,well,contact)
    assert not contact['continuation_evidence']['sides']['R']['visible']
    rgb,well,contact=scene()
    assert not apply(rgb,well,contact,[[423,180,512,220]])


def test_disconnected_hatch_glyphs_are_not_continuation():
    rgb,well,contact=scene()
    for x in [315,345,440,475]:cv2.line(rgb,(x,198),(x+12,201),(80,80,80),1)
    assert apply(rgb,well,contact)


def test_confirmed_chain_and_near_measured_endpoint_are_protected():
    rgb,well,contact=scene();contact['boundary_path_chain_id']='confirmed'
    assert not apply(rgb,well,contact)
    rgb,well,contact=scene();contact['segments'][0]['segment']=[[430.,200.],[700.,200.]]
    assert not apply(rgb,well,contact)


def test_tilted_owner_axis_is_used_for_near_stroke_intersection():
    rgb,well,contact=scene();well['axis']=[[382.,20.],[415.,350.]]
    cv2.line(rgb,(430,210),(510,218),(90,90,90),1)
    assert not apply(rgb,well,contact)
