"""Contrast-based contact candidates without a hard black/white threshold.

Uses OpenCV's LSD, not the GPL GeoTrace implementation. Geological meaning is
still unconfirmed; segments and side disagreement are retained for review.
"""
from __future__ import annotations

import cv2
import numpy as np

# Duplicate detections of one stroke. Constants were fixed by replaying the
# merge on the Разрез_1 development run: 44/78 matched bottoms and 21 whole
# intervals had to stay unchanged while unmatched output dropped 66 -> 60.
# They are not tuned per well and must not be raised blindly: the reference
# contains real boundary pairs only 0.64-0.76 m (~5 px) apart.
MERGE_MAX_DISTANCE_PX = 7.5
MERGE_MAX_SLOPE_DIFF = 0.08
# Count runs outside the shaft. The window must contain both close contacts;
# the shaft's own dark column cannot distinguish two geological strokes.
MERGE_RUN_WINDOW_PX = 6
DARK_INK_THRESHOLD = 200


def _best_segment_slope(contact):
    segments = contact.get('segments') or []
    if not segments:
        return None
    segment = max(segments, key=lambda item: item.get('length_px', 0))['segment']
    (x1, y1), (x2, y2) = segment
    if abs(x2 - x1) < 1:
        return None
    return (y2 - y1) / (x2 - x1)


def same_stroke(first, second, image):
    """True when both contacts are one drawn line seen by two detectors."""
    y1, y2 = first['point_px'][1], second['point_px'][1]
    if abs(y1 - y2) > MERGE_MAX_DISTANCE_PX:
        return False
    slope1, slope2 = _best_segment_slope(first), _best_segment_slope(second)
    if slope1 is None or slope2 is None:
        return False
    if abs(slope1 - slope2) > MERGE_MAX_SLOPE_DIFF:
        return False
    # The shaft makes its own column one continuous dark run even when TWO
    # geological contacts cross it. Inspect independent columns on both sides
    # and project the candidate slope there instead of merging through the shaft.
    x = (first['point_px'][0]+second['point_px'][0])/2
    slope=(slope1+slope2)/2
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image
    counts=[]
    for dx in (-60,-35,-18,18,35,60):
        runs=_dark_runs_in_column(gray,x+dx,(y1+y2)/2+slope*dx)
        if runs is not None and runs>0:counts.append(runs)
    if len(counts)<3:
        return False
    return float(np.median(counts)) <= 1


def _dark_runs_in_column(gray,x,y):
    ix=int(round(x))
    if not 0<=ix<gray.shape[1]:return None
    lo=max(0,int(y)-MERGE_RUN_WINDOW_PX)
    hi=min(gray.shape[0]-1,int(y)+MERGE_RUN_WINDOW_PX)
    if hi<lo:return 0
    dark=gray[lo:hi+1,ix]<DARK_INK_THRESHOLD
    if not dark.any():return 0
    return int(dark[0])+int(np.count_nonzero(np.diff(dark.astype(np.int8))==1))


def _merge_rank(contact):
    """Bilateral evidence outranks one side, Hough outranks LSD alone."""
    return (1 if contact.get('support') == 'bilateral' else 0,
            1 if contact.get('detector') == 'hough' else 0)


def find_contacts_lsd(rgb, axis, roi, exclude_boxes=(), rejected=None):
    log = rejected.append if rejected is not None else (lambda item: None)
    (xt, yt), (xb, yb) = axis[0], axis[-1]
    if yb <= yt:
        return []
    height, width = rgb.shape[:2]
    xmid = (xt + xb) / 2
    left, right = max(0, roi[0], int(xmid - 420)), min(width, roi[2], int(xmid + 420))
    top, bottom = max(roi[1], int(yt + 12)), min(roi[3], int(yb - 12))
    if bottom - top < 20 or right - left < 100:
        return []
    patch = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # Colored curves obscure weak neutral strokes. Small-scale inpainting is
    # preprocessing, not evidence that a reconstructed stroke was observed.
    colored = (np.ptp(patch.astype(np.int16), axis=2) > 65).astype(np.uint8) * 255
    clean = cv2.inpaint(gray, colored, 3, cv2.INPAINT_TELEA)
    for box in exclude_boxes:
        x0, y0, x1, y1 = box
        xa, ya = max(0, int(x0-left)-3), max(0, int(y0-top)-3)
        xx, yy = min(clean.shape[1], int(x1-left)+4), min(clean.shape[0], int(y1-top)+4)
        if xa < xx and ya < yy:
            clean[ya:yy, xa:xx] = 255
    raw = []
    tilt = (xb - xt) / (yb - yt)
    # Columns cut around the axis: the well axis and its tick marks must not
    # feed candidates. A solid window was tried and measured worse on the
    # development run (43/78 matched bottoms, 19 whole intervals vs 44 and 21),
    # so the cut stays.
    for side, a, b in [('L', left, int(xmid-25)), ('R', int(xmid+35), right)]:
        a, b = max(a, left), min(b, right)
        if b-a < 85:
            continue
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(clean[:, a-left:b-left])[0]
        if lines is None:
            continue
        for x1, y1, x2, y2 in lines[:, 0]:
            x1, x2 = float(x1+a), float(x2+a)
            y1, y2 = float(y1+top), float(y2+top)
            dx = x2 - x1
            if abs(dx) < 80:
                log({'reason': 'too_short', 'detector': 'lsd', 'side': side,
                     'point_px': [x1, y1], 'horizontal_span_px': abs(dx), 'limit_px': 80})
                continue
            slope = (y2 - y1) / dx
            if abs(slope) > .8 or abs(1 - slope*tilt) < 1e-6:
                log({'reason': 'slope' if abs(slope) > .8 else 'parallel_to_axis',
                     'detector': 'lsd', 'side': side, 'point_px': [x1, y1],
                     'slope': float(slope)})
                continue
            y = (y1 + slope*(xt-tilt*yt-x1)) / (1-slope*tilt)
            x = xt + tilt*(y-yt)
            # A segment whose projection lands on itself has no gap: the
            # endpoint distance would overstate it for cut-column segments
            # that still reach past the projection point.
            gap = 0. if min(x1, x2) <= x <= max(x1, x2) else min(abs(x-x1), abs(x-x2))
            if not yt+12 < y < yb-12:
                log({'reason': 'outside_axis_span', 'detector': 'lsd', 'side': side,
                     'point_px': [x, y], 'axis_y_px': [yt, yb]})
                continue
            if gap > 170:
                log({'reason': 'gap_to_axis', 'detector': 'lsd', 'side': side,
                     'point_px': [x, y], 'gap_to_axis_px': float(gap), 'limit_px': 170})
                continue
            raw.append({'point_px': [float(x), float(y)], 'side': side, 'slope': float(slope),
                'length_px': float(np.hypot(dx, y2-y1)), 'horizontal_span_px': abs(dx),
                'gap_to_axis_px': float(gap), 'segment': [[x1, y1], [x2, y2]]})
    groups = []
    for record in sorted(raw, key=lambda item: item['point_px'][1]):
        if not groups or record['point_px'][1] - np.median([r['point_px'][1] for r in groups[-1]]) > 4:
            groups.append([record])
        else:
            groups[-1].append(record)
    contacts = []
    for group in groups:
        representatives = []
        for side in ('L', 'R'):
            candidates = [r for r in group if r['side'] == side]
            if candidates:
                representatives.append(max(candidates, key=lambda r: r['length_px']))
        if len(representatives) < 2 and max(r['horizontal_span_px'] for r in representatives) < 140:
            log({'reason': 'single_side_span', 'detector': 'lsd',
                 'point_px': [r['point_px'] for r in representatives],
                 'horizontal_span_px': max(r['horizontal_span_px'] for r in representatives),
                 'limit_px': 140})
            continue
        ys = [r['point_px'][1] for r in representatives]
        y = float(np.mean(ys))
        contacts.append({'point_px': [float(xt+tilt*(y-yt)), y],
            'support': 'bilateral' if len(representatives) == 2 else 'one_sided',
            'side_disagreement_px': float(max(ys)-min(ys)) if len(ys) > 1 else None,
            'segments': representatives, 'method': 'lsd_gray_contrast',
            'selection_basis': 'bilateral_80px_or_single_140px_segment',
            'selected_for_layers': True, 'requires_review': True})
    return contacts


def find_contacts_hybrid(rgb, axis, roi, exclude_boxes=(), rejected=None):
    """Keep Hough's continuous strokes and add weak contrast-based candidates.

    Close detections are one candidate, not independent votes. Two contacts are
    one object only when they agree as lines: similar y at the axis, matching
    slope of their supporting segments, and a single dark run in columns
    outside the shaft. Distance alone is not enough - the reference holds real boundary
    pairs about 5 px apart, and merging those would lose a true layer.
    """
    log = rejected.append if rejected is not None else (lambda item: None)
    from .layers import find_contacts, contact_is_selected
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hough = find_contacts(rgb, axis, roi, exclude_boxes, rejected=rejected)
    lsd = find_contacts_lsd(rgb, axis, roi, exclude_boxes, rejected=rejected)
    selected = [{**c, 'detector': 'hough'} for c in hough if contact_is_selected(c)]
    selected += [{**c, 'detector': 'lsd'} for c in lsd]
    groups = []
    for contact in sorted(selected, key=lambda c: c['point_px'][1]):
        target = next((g for g in groups if same_stroke(g[0], contact, gray)), None)
        if target is None:
            groups.append([contact])
        else:
            target.append(contact)
            if _merge_rank(contact) > _merge_rank(target[0]):
                target[0], target[-1] = target[-1], target[0]
    output = []
    for group in groups:
        chosen = group[0]
        for duplicate in group[1:]:
            log({'reason': 'merged_duplicate', 'detector': duplicate.get('detector'),
                 'point_px': duplicate['point_px'], 'kept_point_px': chosen['point_px'],
                 'distance_px': abs(duplicate['point_px'][1] - chosen['point_px'][1])})
        detectors = sorted({c['detector'] for c in group})
        output.append({**chosen, 'selected_for_layers': True, 'detectors': detectors,
            'method': 'hybrid_contact_candidates',
            'supporting_segments': [s for c in group for s in c['segments']]})
    output += [{**c, 'method': 'hough_unselected', 'selected_for_layers': False,
        'detectors': ['hough']} for c in hough if not contact_is_selected(c)]
    return sorted(output, key=lambda c: c['point_px'][1])
