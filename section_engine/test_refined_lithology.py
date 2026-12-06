"""Safety gates for the integrated recipe, independent of neural weights."""
from copy import deepcopy

import cv2
import numpy as np

from .dense_lithology import tiles_with_mask
from .interval_consensus import consensus
from .observed_strokes import merge_observed_strokes
from .refined_lithology import select_interval
from .stroke_graph import describe, distance, groups


def patches(count=4):
    found = []
    for i in range(count):
        image = np.full((60, 100, 3), 255, np.uint8)
        image[::8, ::8] = 40
        found.append(dict(bbox=[i*100, 0, (i+1)*100, 60], image_rgb=image,
                          valid_mask=np.full((60, 100), 255, np.uint8)))
    return found


def reports(classes):
    return [dict(class_id=cid) for cid in classes]


def test_recognizers_cannot_pool_partial_votes_and_primary_is_protected():
    windows = patches()
    first = reports(['a', 'a', None, None])
    selected, summary, method = select_interval(first, windows, lambda: reports([None, None, 'a', 'a']))
    assert not summary['accepted'] and method == 'primary'
    assert summary['total_weight'] == 4
    _, summary, method = select_interval(first, windows, lambda: reports([None, 'b', 'b', 'b']))
    assert method == 'graph' and summary['class_id'] == 'b' and summary['votes'] == {'b': 3}

    def unused():
        raise AssertionError('Accepted primary layer must be protected')

    _, summary, method = select_interval(reports(['a', 'a', 'a', None]), windows, unused)
    assert method == 'primary' and summary['class_id'] == 'a'


def test_consensus_requires_distinct_pixels_and_agreement_between_views():
    windows = patches()
    ranking = lambda classes: [dict(class_id=cid) for cid in classes]
    rows = [dict(class_id=None, baseline_alternatives=ranking(['a', 'x']),
                 dense_alternatives=ranking(['a', 'x'])) for _ in windows]
    original = deepcopy(rows)
    assert consensus(rows, windows)[1]['class_id'] == 'a'
    assert not consensus(rows[:1], windows[:1])[1]['accepted']
    assert not consensus(rows[:2], [windows[0], deepcopy(windows[0])])[1]['accepted']
    for row in rows[2:]:
        row['dense_alternatives'] = ranking(['b'])
    assert not consensus(rows, windows)[1]['accepted']
    assert original[0] == rows[0] and 'vote_eligible' not in rows[0]


def test_dense_tokens_ignore_hidden_ink_and_preserve_native_patch_dimensions():
    gray = np.full((60, 100), 255, np.uint8)
    gray[15:45, 20:80] = 0
    original = gray.copy()
    assert not list(tiles_with_mask(gray, np.zeros(gray.shape, bool), 112))
    tokens = list(tiles_with_mask(gray, np.ones(gray.shape, bool), 112))
    assert tokens and tokens[0][0].shape == (224, 224) and tokens[0][1].shape == (256,)
    assert np.array_equal(gray, original)


def test_graph_distinguishes_ring_from_cross_and_rejects_clipped_ring():
    ring = np.zeros((80, 80), np.uint8)
    cv2.circle(ring, (40, 40), 20, 1, 3)
    cross = np.zeros_like(ring)
    cv2.line(cross, (15, 40), (65, 40), 1, 3)
    cv2.line(cross, (40, 15), (40, 65), 1, 3)
    a, b = describe(ring), describe(cross)
    assert a['topology'].tolist() == [1., 1., 0., 0., 0.]
    assert b['topology'].tolist() == [1., 0., 0., 4., 1.]
    assert distance(a, b) > .1 and distance(a, a) == 0
    valid = np.ones(ring.shape, bool)
    valid[:, 42:] = False
    assert not groups(255-255*ring, valid)


def test_duplicate_merge_uses_observed_stroke_and_preserves_separate_lines():
    image = np.full((200, 420, 3), 255, np.uint8)
    contacts = [dict(point_px=[210., y], segments=[]) for y in (88., 93.)]
    original = deepcopy(contacts)
    axis, roi = [[210., 5.], [210., 195.]], [0, 0, 420, 200]
    cv2.line(image, (20, 90), (400, 90), (80, 80, 80), 3)
    merged, records = merge_observed_strokes(image, contacts, axis, roi)
    assert len(merged) == 1 and abs(merged[0]['point_px'][1]-90) < .5
    assert records[0]['action'] == 'merge_same_observed_stroke'
    image[:] = 255
    for y in (88, 93):
        cv2.line(image, (20, y), (400, y), (80, 80, 80), 1)
    assert len(merge_observed_strokes(image, contacts, axis, roi)[0]) == 2
    assert contacts == original
