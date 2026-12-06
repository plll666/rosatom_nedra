import cv2
import numpy as np

from .boundary_recovery import recover_confirmed_dashes
from .contact_context import attach_boundary_paths
from .dashed_contacts import find_dash_chains,intersect_dash_chains
from .profile_contacts import merge_profile_contacts


def local(y=330.,slope=0.):
    return dict(point_px=[550.,y],support='bilateral',method='hough_unselected',
                selected_for_layers=False,solid_fraction=.72,reference_line=False,
                segments=[dict(side=side,slope=slope,length_px=200.,
                    segment=[[a,y+slope*(a-550)],[b,y+slope*(b-550)]])
                    for side,a,b in [('L',200,500),('R',590,900)]])


def dashed_scene():
    rgb=np.full((650,1100,3),255,np.uint8);well={'axis':[[550.,50.],[550.,600.]]}
    for x in range(40,1050,28):cv2.line(rgb,(x,330),(x+20,330),(90,90,90),1)
    cv2.line(rgb,(550,50),(550,600),(40,40,40),2)
    chains,_=find_dash_chains(rgb,[0,0,1100,650],[well],dict(candidates=[]))
    return rgb,chains,intersect_dash_chains(well['axis'],chains)


def test_independent_local_and_dash_evidence_recovers_without_moving_point():
    rgb,chains,dashes=dashed_scene();before=rgb.copy();contact=local(330.6)
    actions=recover_confirmed_dashes([contact],dashes)
    assert len(actions)==1 and contact['selected_for_layers']
    assert contact['point_px']==[550.,330.6]
    attach_boundary_paths([contact],chains)
    assert contact['boundary_path_px'] and contact['boundary_path_observed_centers_px']
    np.testing.assert_array_equal(rgb,before)


def test_dash_chain_alone_does_not_add_contact_and_nearby_thin_bed_survives():
    _,_,dashes=dashed_scene();contacts=[]
    assert recover_confirmed_dashes(contacts,dashes)==[] and contacts==[]
    contact=local(335.)
    assert recover_confirmed_dashes([contact],dashes)==[] and not contact['selected_for_layers']


def test_wrong_direction_and_service_or_colored_strokes_not_recovered():
    _,_,dashes=dashed_scene()
    for extra in [dict(reference_line=True),dict(color_rejected=True),dict(support='one_sided')]:
        contact=local();contact.update(extra)
        assert not recover_confirmed_dashes([contact],dashes)
    assert not recover_confirmed_dashes([local(slope=.4)],dashes)


def test_duplicate_preserves_chain_path_for_kept_local_contact():
    rgb=np.full((100,300,3),255,np.uint8)
    kept=dict(point_px=[150.,50.],selected_for_layers=True)
    duplicate=dict(point_px=[150.,51.],selected_for_layers=True,chain_id='measured')
    contacts=merge_profile_contacts(rgb,[kept],[duplicate])
    attach_boundary_paths(contacts,[dict(id='measured',path_px=[[0.,51.],[299.,51.]],observed_x_ranges=[[0,140],[160,299]])])
    assert len(contacts)==1 and contacts[0]['point_px']==[150.,50.]
    assert contacts[0]['supporting_chain_ids']==['measured']
    assert contacts[0]['boundary_path_chain_id']=='measured'
    assert contacts[0]['boundary_path_observed_x_ranges']==[[0,140],[160,299]]


def test_distant_chain_cannot_attach_to_contact_and_point_centers_are_supported():
    contact=dict(point_px=[150.,50.],supporting_chain_ids=['wrong'])
    attach_boundary_paths([contact],[dict(id='wrong',path_px=[[0,100],[299,100]])])
    assert 'boundary_path_px' not in contact
    contact['chain_id']='dotted'
    attach_boundary_paths([contact],[dict(id='dotted',points_px=[[0,50],[299,50]])])
    assert contact['boundary_path_px']==[[0,50],[299,50]]
    assert 'boundary_path_observed_x_ranges' not in contact


def test_path_attachment_clears_stale_observation_kind():
    contact=dict(point_px=[150.,50.],chain_id='dots',boundary_path_observed_x_ranges=[[0,299]])
    attach_boundary_paths([contact],[dict(id='dots',points_px=[[0,50],[299,50]])])
    assert 'boundary_path_observed_x_ranges' not in contact
    assert contact['boundary_path_observed_centers_px']==[[0,50],[299,50]]
