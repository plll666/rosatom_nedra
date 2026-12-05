"""Experimental distant windows inside an image-supported layer band.

This does not infer a rock from elevation or transfer labels between wells.
Unsupported paths are a stop condition, never unrestricted extrapolation.
"""
from __future__ import annotations

import cv2
import numpy as np

from .layers import contact_is_selected
from .patch_voting import patch_quality


PARAMS = dict(min_distance_px=330, max_distance_px=1200, window_width_px=144,
              seed_tolerance_px=4., max_missing_run_px=40, min_path_support=.7,
              max_new_windows=4, shaft_margin_px=24)


def _canonical_path(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        return None
    if np.all(np.diff(points[:, 0]) > 0):
        return points
    points = points[np.argsort(points[:, 0])]
    xs = np.unique(points[:, 0])
    ys = np.array([np.median(points[points[:, 0] == x, 1]) for x in xs])
    return np.column_stack([xs, ys]) if len(xs) >= 2 else None


def boundary_path(point, contacts, chains):
    """Select measured paths passing through the existing well-contact vicinity."""
    x, y = point
    owners = [c for c in contacts if contact_is_selected(c) and abs(c['point_px'][1]-y) < 2]
    paths = []
    for owner in owners:
        points = owner.get('boundary_path_px') or owner.get('trace', {}).get('path_px')
        if points:
            paths.append((f'contact_trace:{x:.3f}:{y:.3f}', points))
    paths.extend((chain['id'], chain['path_px']) for chain in chains if chain.get('path_px'))
    candidates = []
    for key, points in paths:
        path = _canonical_path(points)
        if path is None or not path[0, 0] <= x <= path[-1, 0]:
            continue
        error = abs(float(np.interp(x, path[:, 0], path[:, 1]))-y)
        if error <= PARAMS['seed_tolerance_px']:
            candidates.append((error, -(path[-1, 0]-path[0, 0]), key, path))
    if not candidates:
        return None
    error, _, key, path = min(candidates, key=lambda item: item[:2])
    return dict(id=key, points=path, seed_error_px=error)


def _support(rgb, xs, ys, wells):
    h, w = rgb.shape[:2]
    offsets = np.arange(-2, 3)[:, None]
    yi = np.rint(ys[None, :]+offsets).astype(int)
    inside = (yi >= 0) & (yi < h) & (xs[None, :] >= 0) & (xs[None, :] < w)
    pixels = rgb[np.clip(yi, 0, h-1), np.clip(xs, 0, w-1)[None, :]]
    neutral = np.ptp(pixels.astype(np.int16), axis=2) <= 40
    observed = np.any(inside & neutral & (pixels.mean(axis=2) < 230), axis=0)
    # A shaft is a known interruption; it cannot supply boundary evidence.
    ignored = np.zeros(len(xs), bool)
    for well in wells:
        a, b = np.asarray(well['axis'])[[0, -1]]
        if b[1] <= a[1]:
            continue
        wx = a[0] + (ys-a[1])*(b[0]-a[0])/(b[1]-a[1])
        ignored |= (abs(xs-wx) < PARAMS['shaft_margin_px']) & (ys >= a[1]) & (ys <= b[1])
    return observed, ignored


def supported_band(rgb, top, bottom, contacts, chains, wells, roi):
    upper, lower = boundary_path(top, contacts, chains), boundary_path(bottom, contacts, chains)
    if upper is None or lower is None:
        return None, dict(reason='missing_measured_boundary', upper_found=upper is not None, lower_found=lower is not None)
    if upper['id'] == lower['id']:
        return None, dict(reason='same_boundary_path')
    up, low = upper['points'], lower['points']
    start = max(roi[0], int(np.ceil(max(up[0, 0], low[0, 0]))))
    end = min(roi[2]-1, int(np.floor(min(up[-1, 0], low[-1, 0]))))
    xs = np.arange(start, end+1)
    if len(xs) < 2:
        return None, dict(reason='no_common_boundary_span')
    ty, by = np.interp(xs, up[:, 0], up[:, 1]), np.interp(xs, low[:, 0], low[:, 1])
    observed_top, ignored_top = _support(rgb, xs, ty, wells)
    observed_bottom, ignored_bottom = _support(rgb, xs, by, wells)
    geometric = (by-ty >= 7) & (ty >= roi[1]) & (by < roi[3])
    x = (top[0]+bottom[0])/2
    # A third measured boundary inside the band is evidence of a split or an
    # already merged local interval. Do not follow a band through that split.
    blocked = np.zeros(len(xs), dtype=bool)
    for chain in chains:
        if chain.get('id') in (upper['id'], lower['id']) or not chain.get('path_px'):
            continue
        extra = _canonical_path(chain['path_px'])
        if extra is None:
            continue
        ey = np.interp(xs, extra[:, 0], extra[:, 1])
        interior = ((xs >= extra[0, 0]) & (xs <= extra[-1, 0]) &
                    (ey > ty+6) & (ey < by-6))
        if interior.sum() < 32:
            continue
        observed, ignored = _support(rgb, xs, ey, wells)
        evidence = interior & (observed | ignored)
        changes = np.flatnonzero(np.diff(np.r_[False, evidence, False].astype(np.int8)))
        for a,b in zip(changes[::2], changes[1::2]):
            if b-a >= 32:
                blocked[a:b] = True
    center = int(np.argmin(abs(xs-x)))
    if blocked[center]:
        return None, dict(reason='interior_boundary_at_well')
    if abs(xs[center]-x) > 2 or not geometric[center]:
        return None, dict(reason='disconnected_or_pinched_at_well')
    # Explore continuously from the well and stop at crossing or a long gap.
    limits = []
    for direction in (-1, 1):
        missing = 0; last = center
        for index in range(center+direction, len(xs) if direction > 0 else -1, direction):
            if abs(xs[index]-x) > PARAMS['max_distance_px'] or not geometric[index] or blocked[index]:
                break
            supported = ((observed_top[index] or ignored_top[index]) and
                         (observed_bottom[index] or ignored_bottom[index]))
            missing = 0 if supported else missing+1
            if missing > PARAMS['max_missing_run_px']:
                last = index-direction*(missing-1)
                break
            last = index
        limits.append(last)
    lo, hi = max(0, min(limits)), min(len(xs)-1, max(limits))
    band = dict(xs=xs[lo:hi+1], top=ty[lo:hi+1], bottom=by[lo:hi+1],
                observed_top=observed_top[lo:hi+1], observed_bottom=observed_bottom[lo:hi+1],
                ignored_top=ignored_top[lo:hi+1], ignored_bottom=ignored_bottom[lo:hi+1])
    return band, dict(reason='measured_band', upper_path=upper['id'], lower_path=lower['id'],
                     x_range_px=[int(xs[lo]), int(xs[hi])],
                     seed_error_px=[upper['seed_error_px'], lower['seed_error_px']])


def ocr_boxes(diagnostics):
    boxes = []
    def visit(node):
        if isinstance(node, dict):
            if node.get('bbox') and isinstance(node.get('text'), str):
                boxes.append(node['bbox'])
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)
    visit(diagnostics)
    return boxes


def distant_layer_patches(rgb, well, layer, contacts, chains, wells, roi, exclude_boxes=()):
    top, bottom = layer['top_point_px'], layer['bottom_point_px']
    band, diagnostic = supported_band(rgb, top, bottom, contacts, chains, wells, roi)
    if band is None:
        return [], diagnostic
    xs = band['xs']; center_x = (top[0]+bottom[0])/2
    candidates = []; rejected = []
    width = PARAMS['window_width_px']
    for side, direction in [('L', -1), ('R', 1)]:
        for distance in range(PARAMS['min_distance_px'], PARAMS['max_distance_px'], width):
            xa = int(center_x-distance-width) if direction < 0 else int(center_x+distance)
            xb = xa+width
            selected = (xs >= xa) & (xs < xb)
            if selected.sum() < width*.85:
                continue
            index = np.flatnonzero(selected)
            xa, xb = int(xs[index[0]]), int(xs[index[-1]])+1
            support = []
            for name in ('top', 'bottom'):
                observed = band['observed_'+name][index]
                ignored = band['ignored_'+name][index]
                usable = ~ignored
                support.append(float(observed[usable].mean()) if usable.any() else 0.)
            if min(support) < PARAMS['min_path_support']:
                rejected.append(dict(bbox_x=[xa, xb], reason='weak_boundary_support', support=support)); continue
            ty, by = band['top'][index], band['bottom'][index]
            margin = np.clip(.12*(by-ty), 2., 8.)
            middle = (ty+by)/2
            lo, hi = np.maximum(ty+margin, middle-90), np.minimum(by-margin, middle+90)
            ya, yb = max(roi[1], int(np.floor(lo.min()))), min(roi[3], int(np.ceil(hi.max()))+1)
            if yb <= ya:
                continue
            image = rgb[ya:yb, xa:xb]
            yy, xx = np.mgrid[ya:yb, xa:xb]
            within = (yy > lo[None, :]) & (yy < hi[None, :])
            valid = within & (np.ptp(image.astype(np.int16), axis=2) <= 62)
            for other in wells:
                a, b = np.asarray(other['axis'])[[0, -1]]
                if b[1] <= a[1]:
                    continue
                wx = a[0]+(yy-a[1])*(b[0]-a[0])/(b[1]-a[1])
                valid &= ~((abs(xx-wx) < PARAMS['shaft_margin_px']) & (yy >= a[1]) & (yy <= b[1]))
            for a,b,c,d in exclude_boxes:
                valid &= ~((xx >= a-3)&(xx < c+3)&(yy >= b-3)&(yy < d+3))
            # Remove steep neutral strokes near shafts (black logging curves),
            # without erasing all long horizontal geological symbols.
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            lines = cv2.HoughLinesP(((gray < 180)&valid).astype(np.uint8)*255, 1, np.pi/180, 24,
                                   minLineLength=40, maxLineGap=6)
            curve_mask = np.zeros(valid.shape, np.uint8)
            for x1,y1,x2,y2 in lines[:,0] if lines is not None else []:
                if abs(y2-y1) > 2*abs(x2-x1) and any(abs((x1+x2)/2+xa-other['axis'][0][0]) < 180 for other in wells):
                    cv2.line(curve_mask,(x1,y1),(x2,y2),255,5)
            valid &= curve_mask == 0
            patch = dict(key=f'{side}-distant-{distance}', side=side, bbox=[xa,ya,xb,yb], image_rgb=image,
                         valid_mask=valid.astype(np.uint8)*255, valid_fraction=float(valid.mean()),
                         neutral_purity=float(valid.sum()/max(1,within.sum())), distance_px=distance,
                         boundary_support=min(support), sampling='measured_lateral_band')
            quality = patch_quality(patch)
            if not quality['usable']:
                rejected.append(dict(bbox=patch['bbox'], reason='insufficient_clean_texture', quality=quality)); continue
            patch['quality'] = quality
            candidates.append(patch)
    # Alternate sides and separate coordinates; never make duplicate votes
    # from overlapping windows of the same distant drawing fragment.
    candidates.sort(key=lambda p: (-p['quality']['weight'], p['distance_px']))
    selected = []
    for side in ('L','R'):
        choices = [p for p in candidates if p['side']==side]
        selected.extend(choices[:2])
    selected = selected[:PARAMS['max_new_windows']]
    diagnostic.update(candidate_windows=len(candidates), selected_windows=len(selected), rejected=rejected)
    return selected, diagnostic
