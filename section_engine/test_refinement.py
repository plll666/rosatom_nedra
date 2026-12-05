import cv2
import numpy as np

from .layers import sample_layer_patches
from .contact_context import refine_contact_selection
from .patch_voting import aggregate_reports


def test_thin_curving_layer_samples_stay_between_measured_paths():
    image = np.full((300, 1000, 3), 255, np.uint8)
    xs = np.arange(100, 900)
    upper = 120+12*np.sin((xs-500)/90)
    for x, y in zip(xs, upper):
        image[round(y+4):round(y+11), x] = 80 if x % 12 < 3 else 255
    contacts = [dict(point_px=[500., float(y)], selected_for_layers=True, segments=[],
                     boundary_path_px=np.column_stack([xs, upper+delta]).tolist())
                for y, delta in [(120, 0), (135, 15)]]
    layer = dict(top_point_px=[500., 120.], bottom_point_px=[500., 135.])
    patches = sample_layer_patches(image, {}, layer, contacts)
    assert len(patches) >= 2
    for patch in patches:
        xa, ya, xb, yb = patch['bbox']
        yy, xx = np.nonzero(patch['valid_mask'])
        actual_upper = 120+12*np.sin((xx+xa-500)/90)
        assert np.all(yy+ya > actual_upper+1)
        assert np.all(yy+ya < actual_upper+14)
    assert sample_layer_patches(image, {}, layer, contacts, adaptive=False) == []


def test_blank_thin_layer_and_crossing_boundaries_do_not_invent_texture():
    image = np.full((300, 1000, 3), 255, np.uint8)
    layer = dict(top_point_px=[500., 120.], bottom_point_px=[500., 130.])
    assert sample_layer_patches(image, {}, layer) == []


def test_same_rock_contact_survives_without_texture_difference():
    image = np.full((300, 700, 3), 255, np.uint8)
    cv2.line(image, (100, 150), (600, 150), (20, 20, 20), 2)
    contact = dict(point_px=[350, 150], selected_for_layers=True, support='bilateral',
                   segments=[dict(segment=[[100, 150], [600, 150]], slope=0, side='L')])
    refine_contact_selection(image, [contact])
    assert contact['selected_for_layers']
    assert contact['context_evidence']['action'] == 'preserve'


def test_short_isolated_hatch_does_not_split_homogeneous_layer():
    image = np.full((300, 700, 3), 255, np.uint8)
    cv2.line(image, (200, 150), (235, 150), (20, 20, 20), 2)
    contact = dict(point_px=[350, 150], selected_for_layers=True, support='one_sided',
                   segments=[dict(segment=[[200, 150], [235, 150]], slope=0, side='L')])
    refine_contact_selection(image, [contact])
    assert not contact['selected_for_layers']


def patch(x):
    image = np.full((40, 100, 3), 255, np.uint8)
    image[::4, ::4] = 0
    return dict(image_rgb=image, valid_mask=np.full((40, 100), 255, np.uint8), bbox=[x, 0, x+100, 40])


def test_duplicate_windows_cannot_outvote_two_independent_samples():
    patches = [patch(0), patch(0), patch(200), patch(400)]
    reports = [dict(class_id=c) for c in ['wrong', 'wrong', 'right', 'right']]
    result = aggregate_reports(reports, patches)
    assert result['accepted'] and result['class_id'] == 'right'
    assert result['independent_windows'] == 3


def test_unknown_votes_and_single_window_do_not_force_a_name():
    reports = [dict(class_id=c) for c in ['A', None, None]]
    assert not aggregate_reports(reports, [patch(0), patch(200), patch(400)])['accepted']
    assert not aggregate_reports([dict(class_id='A')], [patch(0)])['accepted']


def test_weak_but_continuous_boundary_with_texture_change_can_be_recovered():
    image = np.full((300, 700, 3), 255, np.uint8)
    for x in range(100, 600, 8):
        cv2.line(image, (x, 155), (x, 210), (70, 70, 70), 2)
    cv2.line(image, (100, 150), (600, 150), (80, 80, 80), 2)
    contact = dict(point_px=[350, 150], selected_for_layers=False, solid_fraction=.85,
                   support='bilateral', segments=[dict(segment=[[100, 150], [600, 150]], slope=0, side='L')])
    refine_contact_selection(image, [contact])
    assert contact['selected_for_layers']
    assert contact['context_evidence']['action'] == 'recover_supported_texture_transition'


def test_three_sparse_consistent_samples_are_not_overruled_by_one_dense_sample():
    patches = [patch(0), patch(200), patch(400), patch(600)]
    for item in patches[:3]:
        item['image_rgb'][:] = 255
        item['image_rgb'][::8, ::8] = 0
    patches[3]['image_rgb'][::2] = 0
    reports = [dict(class_id=c) for c in ['sparse', 'sparse', 'sparse', 'dense']]
    result = aggregate_reports(reports, patches)
    assert result['accepted'] and result['class_id'] == 'sparse'
