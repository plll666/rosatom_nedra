"""Quality and pixel-overlap checks for independent lithology evidence."""
from __future__ import annotations
from collections import Counter, defaultdict

import cv2
import numpy as np


def patch_quality(patch):
    valid = patch['valid_mask'] > 0
    gray = cv2.cvtColor(patch['image_rgb'], cv2.COLOR_RGB2GRAY)
    area = int(valid.sum())
    ink = int(np.count_nonzero(valid & (gray < 213)))
    purity = float(patch.get('neutral_purity', 1.))
    usable = area >= 250 and ink >= 12 and purity >= .6
    # Density is a property of the rock symbol, not evidence quality.
    # Bound the weight so one dense sample cannot overrule three sparse ones.
    weight = float(.6 + .4*purity*np.clip(np.sqrt(area/4000), .25, 1.))
    return dict(usable=usable, weight=weight if usable else 0., valid_area_px=area,
                ink_pixels=ink, neutral_purity=purity)


def overlap_fraction(a, b):
    ax, ay, ar, ab = a['bbox']; bx, by, br, bb = b['bbox']
    x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ar, br), min(ab, bb)
    if x1 <= x0 or y1 <= y0:
        return 0.
    av = a['valid_mask'][y0-ay:y1-ay, x0-ax:x1-ax] > 0
    bv = b['valid_mask'][y0-by:y1-by, x0-bx:x1-bx] > 0
    return float(np.count_nonzero(av & bv)/max(1, min(np.count_nonzero(a['valid_mask']), np.count_nonzero(b['valid_mask']))))


def aggregate_reports(reports, patches, *, quality_voting=True):
    if not quality_voting:
        counts = Counter(r['class_id'] for r in reports if r['class_id'] is not None)
        winner, count = counts.most_common(1)[0] if counts else (None, 0)
        accepted = winner is not None and count*2 > len(reports)
        return dict(accepted=accepted, class_id=winner if accepted else None, windows=len(reports),
                    votes=dict(counts), reason='strict_majority' if accepted else 'no_windows' if not reports else 'no_strict_majority')
    qualities = [patch_quality(patch) for patch in patches]
    selected = []
    for index in sorted(range(len(patches)), key=lambda i: (-qualities[i]['weight'], i)):
        quality = qualities[index]
        duplicate = next((j for j in selected if overlap_fraction(patches[index], patches[j]) > .35), None)
        eligible = quality['usable'] and duplicate is None
        reports[index].update(vote_eligible=eligible, patch_quality=quality,
                              duplicate_of=duplicate)
        if eligible:
            selected.append(index)
    counts = Counter(reports[i]['class_id'] for i in selected if reports[i]['class_id'] is not None)
    weights = defaultdict(float)
    for i in selected:
        if reports[i]['class_id'] is not None:
            weights[reports[i]['class_id']] += qualities[i]['weight']
    winner = max(weights, key=weights.get) if weights else None
    total = sum(qualities[i]['weight'] for i in selected)  # unknowns remain abstentions
    accepted = winner is not None and counts[winner] >= 2 and weights[winner] > .55*total
    reason = ('quality_majority' if accepted else 'no_windows' if not reports else
              'insufficient_independent_windows' if len(selected) < 2 else 'no_quality_majority')
    return dict(accepted=accepted, class_id=winner if accepted else None, windows=len(reports),
                independent_windows=len(selected), votes=dict(counts), weighted_votes=dict(weights),
                total_weight=total, reason=reason)
