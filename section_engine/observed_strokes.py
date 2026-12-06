"""Merge at most two contacts supported by the same observed raster stroke.

This is the geometry used by recipe 37. Separate nearby thin lines are retained.
The representative is fitted to visible grayscale runs on both sides of a shaft.
"""
from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np

from .layers import boundary_y

PARAMETERS = dict(max_axis_separation_px=15, max_median_path_separation_px=9,
    min_shared_run_fraction=.85, min_supported_fraction=.45, min_supported_columns=60,
    half_span_px=140, shaft_gap_px=16, corridor_px=8, ink_gray_threshold=235,
    max_run_width_px=9, min_side_samples=18, min_total_samples=55,
    max_near_axis_gap_px=45, max_fit_residual_px=1.5, max_shift_px=8, robust_cutoff_px=2.25)


def shared_run(rgb, first, second, roi):
    x = float(np.mean([first['point_px'][0], second['point_px'][0]]))
    xs = np.arange(max(roi[0], round(x)-140), min(roi[2], round(x)+141))
    xs = xs[abs(xs-x) > 16]
    upper = boundary_y(first, xs, first['point_px'])
    lower = boundary_y(second, xs, second['point_px'])
    same = eligible = 0
    for ix, ya, yb in zip(xs, upper, lower, strict=True):
        if abs(yb-ya) > 12:
            continue
        lo, hi = max(roi[1], int(min(ya, yb))-5), min(roi[3], int(max(ya, yb))+7)
        if hi-lo < 3:
            continue
        column = rgb[lo:hi, ix]
        neutral = np.ptp(column.astype(np.int16), axis=1) <= 62
        gray = cv2.cvtColor(column[None, :, :], cv2.COLOR_RGB2GRAY)[0]
        dark = (gray < 235) & neutral
        edges = np.diff(np.r_[0, dark, 0].astype(np.int8))
        runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))

        def closest(y):
            candidates = [(max(a+lo-y, y-(b-1+lo), 0), k) for k, (a, b) in enumerate(runs)
                          if b-a <= 9 and a > 0 and b < len(dark)]
            distance, k = min(candidates, default=(1e9, -1))
            return k if distance <= 3 else None

        a, b = closest(ya), closest(yb)
        if a is not None and b is not None:
            eligible += 1
            same += int(a == b)
    return dict(sampled_columns=len(xs), supported_columns=eligible, same_run_columns=same,
        same_run_fraction=same/max(1, eligible), supported_fraction=eligible/max(1, len(xs)),
        median_path_separation_px=float(np.median(abs(upper-lower))) if len(xs) else float('inf'))


def same_stroke(info):
    return (info['same_run_fraction'] >= PARAMETERS['min_shared_run_fraction']
        and info['supported_fraction'] >= PARAMETERS['min_supported_fraction']
        and info['supported_columns'] >= PARAMETERS['min_supported_columns']
        and info['median_path_separation_px'] <= PARAMETERS['max_median_path_separation_px'])


def fit_contact(rgb, contact, axis, roi):
    x, y = contact['point_px']
    xs = np.arange(max(roi[0], round(x)-140), min(roi[2], round(x)+141))
    expected = boundary_y(contact, xs, [x, y])
    points = []
    for ix, ey in zip(xs, expected):
        if abs(ix-x) < 16:
            continue
        lo, hi = max(roi[1], round(ey)-8), min(roi[3], round(ey)+9)
        if hi-lo < 3:
            continue
        column = rgb[lo:hi, ix]
        gray = cv2.cvtColor(column[None, :, :], cv2.COLOR_RGB2GRAY)[0]
        dark = (gray < 235) & (np.ptp(column.astype(np.int16), axis=1) <= 62)
        edges = np.diff(np.r_[0, dark, 0].astype(np.int8))
        candidates = []
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if a == 0 or b == len(dark) or b-a > 9:
                continue
            weights = 235-gray[a:b].astype(float)
            cy = float(np.average(np.arange(lo+a, lo+b), weights=weights))
            if abs(cy-ey) <= 7.5:
                candidates.append((abs(cy-ey), cy, float(weights.mean()), b-a))
        if candidates:
            _, cy, contrast, thickness = min(candidates)
            points.append([float(ix), cy, contrast, float(thickness)])
    points = np.asarray(points, float).reshape(-1, 4)
    if len(points) < PARAMETERS['min_total_samples']:
        return None, dict(reason='too_few_observed_centres', samples=len(points))
    dx = (points[:, 0]-x)/140
    design = np.column_stack([np.ones(len(dx)), dx, dx*dx])
    weights = np.minimum(points[:, 2]/80, 1.)/(1.+dx*dx)
    keep = np.ones(len(dx), bool)
    for _ in range(6):
        if keep.sum() < PARAMETERS['min_total_samples']:
            break
        sw = np.sqrt(weights[keep])
        coeff = np.linalg.lstsq(design[keep]*sw[:, None], points[keep, 1]*sw, rcond=None)[0]
        residual = points[:, 1]-design@coeff
        next_keep = np.abs(residual) <= PARAMETERS['robust_cutoff_px']
        if np.array_equal(keep, next_keep):
            break
        keep = next_keep
    sides = [keep & (dx < 0), keep & (dx > 0)]
    side_counts = [int(k.sum()) for k in sides]
    near = [float(np.min(abs(points[k, 0]-x))) if k.any() else 1e9 for k in sides]
    residual = float(np.median(abs(points[keep, 1]-design[keep]@coeff))) if keep.any() else 1e9
    info = dict(observed_samples=len(points), retained_samples=int(keep.sum()), side_samples=side_counts,
        nearest_samples_px=near, median_residual_px=residual, coefficient=coeff.tolist())
    if (keep.sum() < PARAMETERS['min_total_samples'] or min(side_counts) < PARAMETERS['min_side_samples']
            or max(near) > PARAMETERS['max_near_axis_gap_px'] or residual > PARAMETERS['max_fit_residual_px']):
        return None, dict(info, reason='unsupported_local_fit')
    (xt, yt), (xb, yb) = axis[0], axis[-1]
    new_y = float(coeff[0])
    for _ in range(5):
        new_x = xt+(xb-xt)*(new_y-yt)/(yb-yt)
        local = (new_x-x)/140
        new_y = float(coeff @ [1., local, local*local])
    if abs(new_y-y) > PARAMETERS['max_shift_px']:
        return None, dict(info, reason='shift_exceeds_corridor', proposed_y_px=new_y)
    path_x = np.linspace(x-140, x+140, 57)
    path_dx = (path_x-x)/140
    path_y = coeff[0]+coeff[1]*path_dx+coeff[2]*path_dx*path_dx
    return dict(point_px=[float(new_x), new_y], boundary_path_px=np.column_stack([path_x, path_y]).tolist()), dict(
        info, reason='accepted', shift_y_px=new_y-y)


def representative(rgb, first, second, axis, roi):
    contact = deepcopy(first)
    point = np.mean([first['point_px'], second['point_px']], axis=0).tolist()
    xs = np.arange(max(roi[0], round(point[0])-315), min(roi[2], round(point[0])+316))
    ys = (boundary_y(first, xs, first['point_px'])+boundary_y(second, xs, second['point_px']))/2
    contact['point_px'] = point
    contact['boundary_path_px'] = np.column_stack([xs, ys]).tolist()
    updated, info = fit_contact(rgb, contact, axis, roi)
    if updated is None:
        return None, info
    contact.update(updated)
    contact.update(selected_for_layers=True, used_for_layers=True, duplicate_merge_evidence=info)
    return contact, info


def merge_observed_strokes(rgb, contacts, axis, roi):
    """Input is the ordered set of contacts already retained by build_layers."""
    retained, records = [], []
    index = 0
    while index < len(contacts):
        first = contacts[index]
        if (index+1 < len(contacts)
                and contacts[index+1]['point_px'][1]-first['point_px'][1] <= PARAMETERS['max_axis_separation_px']):
            second = contacts[index+1]
            evidence = shared_run(rgb, first, second, roi)
            merged, fit_info = None, {}
            action = 'retain_separate'
            if same_stroke(evidence):
                merged, fit_info = representative(rgb, first, second, axis, roi)
                if merged is not None:
                    preceding = retained[-1]['point_px'][1] if retained else axis[0][1]
                    following = contacts[index+2]['point_px'][1] if index+2 < len(contacts) else axis[-1][1]
                    if preceding+3.05 < merged['point_px'][1] < following-3.05:
                        action = 'merge_same_observed_stroke'
                    else:
                        merged, action = None, 'retain_to_preserve_neighbours'
                else:
                    action = 'retain_without_supported_centre'
            records.append(dict(source_indices=[index+1, index+2],
                old_points_px=[first['point_px'], second['point_px']], action=action,
                evidence=evidence, fit=fit_info, new_point_px=merged['point_px'] if merged else None))
            if merged is not None:
                retained.append(merged)
                index += 2
                continue
        retained.append(deepcopy(first))
        index += 1
    return retained, records
