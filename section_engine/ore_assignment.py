"""Unique profile-wide ownership of ore labels, with explicit rejection reasons."""
from __future__ import annotations

import re

from .ore import parse_ore_label


def _overlap(first, second):
    a, b = first['bbox'], second['bbox']
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return area / max(smaller, 1)


def assign_ore_labels(wells, records):
    """Each physical label can belong to only one well; ambiguous labels abstain.

    Explicit well-number captions outrank proximity. Without a caption, require
    a clear closest owner. Check thickness, well depth and location before use.
    Returns {well_id: [(record, parsed_label), ...]}, diagnostics.
    """
    assigned = {w['id']: [] for w in wells}
    rejected = []
    groups = []
    for record in records:
        label = parse_ore_label(record['text'])
        if label is None:
            continue
        group = next((g for g in groups if _overlap(g[0][0], record) > .5), None)
        if group is None:
            groups.append([(record, label)])
        else:
            group.append((record, label))
    numbers = {str(w['number']['value']) for w in wells}
    captions = [r for r in records if re.fullmatch(r'\d{1,6}[A-Za-zА-Яа-я]?', r['text'].strip())
        and r['text'].strip() in numbers]
    for group in groups:
        record, label = max(group, key=lambda item: item[0].get('score', 0))
        diagnostic = {'record': record, 'label': label}
        signatures = {(l['top_depth_m'], l['bottom_depth_m'], l['content_percent'], l['thickness_m']) for _, l in group}
        if len(signatures) > 1:
            rejected.append({**diagnostic, 'reason': 'conflicting_ocr_readings'})
            continue
        if not label['thickness_consistent']:
            rejected.append({**diagnostic, 'reason': 'inconsistent_thickness'})
            continue
        box = record['bbox'];cx = (box[0]+box[2])/2
        nearby = []
        for caption in captions:
            cb = caption['bbox'];dx = abs((cb[0]+cb[2])/2-cx);dy = box[1]-cb[3]
            if dx <= 120 and -5 <= dy <= 90:
                nearby.append((max(0, dy)+.3*dx, caption['text'].strip()))
        best_caption = {}
        for distance, number in nearby:
            best_caption[number] = min(distance, best_caption.get(number, float('inf')))
        nearby = sorted((distance, number) for number, distance in best_caption.items())
        if len(nearby)>1 and nearby[1][0]-nearby[0][0]<10 and nearby[1][1]!=nearby[0][1]:
            rejected.append({**diagnostic, 'reason': 'ambiguous_well_caption'})
            continue
        owner_number = nearby[0][1] if nearby else None
        owners = []
        for well in wells:
            if owner_number is not None and str(well['number']['value']) != owner_number:
                continue
            x = well['axis'][-1][0];bottom_y = well['axis'][-1][1]
            if abs(cx-x) > (300 if owner_number is not None else 180) or not bottom_y-80 <= box[1] <= bottom_y+450:
                continue
            owners.append((abs(cx-x), well))
        owners.sort(key=lambda pair: pair[0])
        if not owners:
            rejected.append({**diagnostic, 'reason': 'no_spatial_owner', 'caption_number': owner_number})
            continue
        if owner_number is None and len(owners)>1 and owners[1][0]-owners[0][0]<30:
            rejected.append({**diagnostic, 'reason': 'ambiguous_spatial_owner'})
            continue
        well = owners[0][1]
        total = well['total_depth_m']['value']
        if total is None or label['bottom_depth_m']>total+.1:
            rejected.append({**diagnostic, 'reason': 'outside_known_well_depth', 'well_id': well['id']})
            continue
        # Check the nearest spatial owner first; a physically invalid label
        # must not be reassigned to a farther, deeper neighbouring well.
        assigned[well['id']].append((record, label))
    for wid, items in assigned.items():
        items.sort(key=lambda item: item[1]['top_depth_m'])
        conflict = set()
        for i, (_, first) in enumerate(items):
            for j in range(i+1, len(items)):
                if items[j][1]['top_depth_m'] < first['bottom_depth_m']-.1:
                    conflict.update((i, j))
        for i in sorted(conflict):
            record, label = items[i]
            rejected.append({'record': record, 'label': label, 'well_id': wid, 'reason': 'overlapping_label_intervals'})
        assigned[wid] = [item for i, item in enumerate(items) if i not in conflict]
    return assigned, {'physical_labels': len(groups), 'accepted_labels': sum(map(len, assigned.values())), 'rejected': rejected}
