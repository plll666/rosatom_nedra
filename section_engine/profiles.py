"""Geometric profile proposals; OCR confirmation is required before accepting one."""
from __future__ import annotations

from datetime import datetime, timezone

import cv2
import numpy as np


MAX_PROFILE_PROPOSALS = 8
# Dense proposals tend to be whole tables or sheets with many grid lines. Feeding
# all their candidate axes to OCR can multiply the expensive per-axis OCR work.
MAX_AXES_PER_PROPOSAL = 24
HORIZONTAL_RULE_MIN_ORIGINAL_PX = 60
TABLE_RULE_MIN_COUNT = 8
TABLE_RULE_MIN_DENSITY = .07
TABLE_RULE_MAX_GAP_CV = .7
MIN_PANEL_HEIGHT = 200
PANEL_FRAME_DARK_THRESHOLD = 90
PANEL_FRAME_COVERAGE = .985


def propose_profile_rois(rgb):
    """Return bounded geometric ROI proposals for a nonempty RGB image."""
    proposals, _rejected = _propose_profile_rois(rgb)
    return proposals


def _propose_profile_rois(rgb):
    """Propose within each full-width framed panel, never across a divider."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        return [], []
    h, w = rgb.shape[:2]
    panels = detect_image_panels(rgb)
    all_proposals = []
    rejected = []
    panel_candidates = []
    for panel_index, panel_bbox in enumerate(panels):
        x0, y0, x1, y1 = panel_bbox
        local_proposals, local_rejected = _propose_panel_rois(rgb[y0:y1, x0:x1])
        local_proposals = [_offset_item(item, x0, y0, panel_bbox) for item in local_proposals]
        local_rejected = [_offset_item(item, x0, y0, panel_bbox) for item in local_rejected]
        rejected.extend(local_rejected)
        panel_candidates.append((panel_index, panel_bbox, local_proposals, local_rejected))

    if len(panels) > 1:
        # A full-width frame is strong evidence that each panel is a separate
        # source raster/profile. Merge the non-table candidate shafts inside
        # that panel, including shafts whose visible vertical extents do not
        # overlap. Keep table residuals in diagnostics for review.
        for panel_index, panel_bbox, local_proposals, local_rejected in panel_candidates:
            x0, y0, x1, y1 = panel_bbox
            candidates = []
            for proposal in local_proposals:
                for segment in proposal['segments']:
                    gx, gy0, gy1 = segment
                    candidates.append(segment)
            if not candidates:
                continue
            # In the first framed panel, multiple real shafts can have
            # nonoverlapping vertical extents. Retain non-table segments in its
            # upper plot band. Later panels use their strongest, uppermost
            # multi-axis cluster; isolated title-block shafts are lower down.
            panel_h = y1 - y0
            if panel_index == 0:
                candidates = [segment for segment in candidates
                              if (segment[1] + segment[2]) / 2 <= y0 + .82 * panel_h]
            else:
                available = [proposal for proposal in local_proposals
                             if any(segment in candidates for segment in proposal['segments'])]
                if available:
                    primary = min(available, key=lambda proposal:
                                  (-proposal['axis_columns'],
                                   (proposal['bbox'][1] + proposal['bbox'][3]) / 2))
                    candidates = [segment for segment in primary['segments'] if segment in candidates]
            xs = [segment[0] for segment in candidates]
            top = min(segment[1] for segment in candidates)
            bottom = max(segment[2] for segment in candidates)
            distinct = []
            for x in sorted(xs):
                if not distinct or x - distinct[-1] > 60:
                    distinct.append(x)
            bbox = [max(x0, int(min(xs) - 440)), max(y0, int(top - 250)),
                    min(x1, int(max(xs) + 440)), min(y1, int(bottom + 100))]
            all_proposals.append({'bbox': bbox, 'panel_bbox': panel_bbox, 'panel_index': panel_index,
                                  'axis_columns': len(distinct), 'segments': candidates,
                                  'method': 'framed_image_panel', 'requires_review': True})
    else:
        all_proposals = [proposal for _i, _panel, proposals, _rejected in panel_candidates
                         for proposal in proposals]
    if len(panels) > 1:
        all_proposals.sort(key=lambda proposal: (proposal['panel_index'], -proposal['axis_columns']))
    else:
        all_proposals.sort(key=lambda proposal: (-proposal['axis_columns'],
                                                  -(proposal['bbox'][2] - proposal['bbox'][0])))
    if len(all_proposals) > MAX_PROFILE_PROPOSALS:
        for proposal in all_proposals[MAX_PROFILE_PROPOSALS:]:
            rejected.append({'bbox': proposal['bbox'], 'panel_bbox': proposal.get('panel_bbox'),
                             'axis_columns': proposal['axis_columns'], 'reason': 'proposal_limit'})
    return all_proposals[:MAX_PROFILE_PROPOSALS], rejected


def detect_image_panels(rgb):
    """Return canonical image panels separated by near-black full-width frames."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        return []
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    coverage = (gray < PANEL_FRAME_DARK_THRESHOLD).mean(axis=1)
    rows = np.flatnonzero(coverage >= PANEL_FRAME_COVERAGE)
    bands = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1) if len(rows) else []
    boundaries = []
    for band in bands:
        if not len(band):
            continue
        divider = int(round((int(band[0]) + int(band[-1]) + 1) / 2))
        if divider < MIN_PANEL_HEIGHT or height - divider < MIN_PANEL_HEIGHT:
            continue
        if not boundaries or divider - boundaries[-1] >= MIN_PANEL_HEIGHT:
            boundaries.append(divider)
    edges = [0] + boundaries + [height]
    return [[0, top, width, bottom] for top, bottom in zip(edges, edges[1:])
            if bottom - top >= MIN_PANEL_HEIGHT]


def _offset_item(item, x_offset, y_offset, panel_bbox):
    translated = dict(item)
    if 'bbox' in translated and isinstance(translated['bbox'], list):
        translated['bbox'] = [translated['bbox'][0] + x_offset, translated['bbox'][1] + y_offset,
                              translated['bbox'][2] + x_offset, translated['bbox'][3] + y_offset]
    for key in ('segment', 'segments', 'ruled_seeds', 'residual_seeds'):
        if key not in translated:
            continue
        segments = [translated[key]] if key == 'segment' else translated[key]
        shifted = [[x + x_offset, a + y_offset, b + y_offset] for x, a, b in segments]
        translated[key] = shifted[0] if key == 'segment' else shifted
    translated['panel_bbox'] = panel_bbox
    return translated


def _propose_panel_rois(rgb):
    """Build proposals and retain metrics for long, regular table-rule rejects."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        return [], []
    h, w = rgb.shape[:2]
    factor = min(1., 2200 / max(h, w))
    small = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    ink = ((gray < 160) & (np.ptp(small.astype(np.int16), axis=2) < 75)).astype(np.uint8) * 255
    # Preserve thin, faint neutral shafts before area downsampling can erase
    # them. Similar to find_axes, pool dark minima and then nearest-resize.
    full_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    full_gray[np.ptp(rgb.astype(np.int16), axis=2) > 85] = 255
    pooled = cv2.erode(full_gray, np.ones((2, 2), np.uint8))
    faint = cv2.resize(pooled, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    faint_ink = (faint < 225).astype(np.uint8) * 255
    rule_width = max(5, round(HORIZONTAL_RULE_MIN_ORIGINAL_PX * factor))
    horizontal_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, rule_width), np.uint8))
    minimum = max(40, round(max(160, h * .055) * factor))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((minimum, 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(vertical)
    raw = []
    for x, y, cw, ch, _area in stats[1:]:
        if ch < minimum or ch / max(cw, 1) < 8:
            continue
        raw.append([(x + cw / 2) / factor, y / factor, (y + ch) / factor])
    faint_minimum = max(40, round(120 * factor))
    faint_vertical = cv2.morphologyEx(faint_ink, cv2.MORPH_OPEN,
                                      np.ones((faint_minimum, 1), np.uint8))
    _, _, faint_stats, _ = cv2.connectedComponentsWithStats(faint_vertical)
    for x, y, cw, ch, _area in faint_stats[1:]:
        if ch / factor < 120 or ch / max(cw, 1) < 8:
            continue
        raw.append([(x + cw / 2) / factor, y / factor, (y + ch) / factor])
    lines = cv2.HoughLinesP(cv2.Canny(ink, 40, 120), 1, np.pi / 180, 40,
                            minLineLength=minimum, maxLineGap=round(25 * factor))
    for xa, ya, xb, yb in [] if lines is None else lines[:, 0]:
        if abs(xb - xa) > max(1, abs(yb - ya)) * .085:
            continue
        raw.append([(xa + xb) / 2 / factor, min(ya, yb) / factor, max(ya, yb) / factor])
    evaluated = []
    rejected = []
    for x, a, b in sorted(raw, key=lambda s: -(s[2] - s[1])):
        if b - a > .82 * h or not .025 * w < x < .975 * w:
            continue
        if any(abs(x - old['segment'][0]) < 35
               and min(b, old['segment'][2]) - max(a, old['segment'][1]) >
               .65 * min(b - a, old['segment'][2] - old['segment'][1]) for old in evaluated):
            continue
        segment = [float(x), float(a), float(b)]
        metrics = _horizontal_rule_metrics(horizontal_rules, factor, segment)
        evaluated.append({'segment': segment, **metrics, 'table_like': _is_table_rule_segment(metrics)})

    # Filter individual ruled seeds before they can connect a table's vertical
    # grid to nearby page structure. Then reject any residual fragment of a
    # dense cluster when most of its original segments were ruled table lines.
    groups = _cluster_segments(evaluated, w)
    seeds = []
    for group in groups:
        ruled = [item for item in group if item['table_like']]
        remaining = [item['segment'] for item in group if not item['table_like']]
        ratio = len(ruled) / max(1, len(group))
        if len(group) >= 4 and len(ruled) >= 3 and ratio >= .6:
            xs = [item['segment'][0] for item in group]
            top = min(item['segment'][1] for item in group)
            bottom = max(item['segment'][2] for item in group)
            rejected.append({'bbox': [max(0, int(min(xs) - 440)), max(0, int(top - 250)),
                                      min(w, int(max(xs) + 440)), min(h, int(bottom + 100))],
                             'axis_columns': len(group), 'table_rule_segments': len(ruled),
                             'remainder_segments': len(remaining), 'table_rule_ratio': ratio,
                             'ruled_seeds': [item['segment'] for item in ruled],
                             'residual_seeds': remaining,
                             'reason': 'table_dominated_vertical_cluster'})
            # Keep these sparse non-table vertical structures as their own
            # candidates; they may be well shafts beside a measurement table.
            seeds.extend(remaining)
            continue
        for item in ruled:
            rejected.append({'segment': item['segment'], 'rule_count': item['rule_count'],
                             'rule_density': item['rule_density'], 'gap_cv': item['gap_cv'],
                             'reason': 'regular_horizontal_table_rules'})
        seeds.extend(remaining)
    groups = _cluster_segments([{'segment': seed} for seed in seeds], w)
    groups = [[item['segment'] for item in group] for group in groups]
    proposals = []
    for group in groups:
        xs = [s[0] for s in group]
        top, bottom = min(s[1] for s in group), max(s[2] for s in group)
        box = [max(0, int(min(xs) - 440)), max(0, int(top - 250)),
               min(w, int(max(xs) + 440)), min(h, int(bottom + 100))]
        distinct = []
        for x in sorted(xs):
            if not distinct or x - distinct[-1] > 60:
                distinct.append(x)
        if bottom - top < 160:
            continue
        proposals.append({'bbox': box, 'axis_columns': len(distinct), 'segments': group,
                          'method': 'vertical_structure_groups', 'requires_review': True})
    proposals = sorted(proposals, key=lambda p: (-p['axis_columns'], -(p['bbox'][2] - p['bbox'][0])))
    proposals, merged = _merge_overlapping_proposals(proposals)
    rejected.extend(merged)
    if len(proposals) > MAX_PROFILE_PROPOSALS:
        for proposal in proposals[MAX_PROFILE_PROPOSALS:]:
            rejected.append({'bbox': proposal['bbox'], 'axis_columns': proposal['axis_columns'],
                             'reason': 'proposal_limit'})
    return proposals[:MAX_PROFILE_PROPOSALS], rejected


def _merge_overlapping_proposals(proposals):
    """Keep the full extent of shafts split across overlapping proposal groups."""
    groups = []
    diagnostics = []
    for proposal in proposals:
        combined = {**proposal, 'bbox': list(proposal['bbox']),
                    'segments': list(proposal['segments'])}
        remaining = list(groups)
        groups = []
        # A newly joined fragment may link two previously separate groups.
        while remaining:
            joined = False
            for prior in remaining:
                shared = any(abs(segment[0] - old[0]) < 60 and
                    min(segment[2], old[2]) - max(segment[1], old[1]) >
                    .25 * min(segment[2] - segment[1], old[2] - old[1])
                    for segment in combined['segments'] for old in prior['segments'])
                if not shared:
                    continue
                diagnostics.append({'bbox': list(combined['bbox']),
                                    'axis_columns': combined['axis_columns'],
                                    'reason': 'merged_overlapping_axis_proposal'})
                a, b = combined['bbox'], prior['bbox']
                combined['bbox'] = [min(a[0], b[0]), min(a[1], b[1]),
                                    max(a[2], b[2]), max(a[3], b[3])]
                combined['segments'].extend(prior['segments'])
                remaining.remove(prior)
                joined = True
                break
            if not joined:
                groups.extend(remaining)
                break
        xs = []
        for x, _top, _bottom in sorted(combined['segments']):
            if not xs or x - xs[-1] > 60:
                xs.append(x)
        combined['axis_columns'] = len(xs)
        groups.append(combined)
    return sorted(groups, key=lambda p: (-p['axis_columns'], -(p['bbox'][2] - p['bbox'][0]))), diagnostics


def _horizontal_rule_metrics(horizontal_mask, factor, segment):
    x, top, bottom = segment
    sx = round(x * factor)
    y0 = max(0, round(top * factor))
    y1 = min(horizontal_mask.shape[0], round(bottom * factor))
    if y1 <= y0 or sx < 0 or sx >= horizontal_mask.shape[1]:
        return {'rule_count': 0, 'rule_density': 0.0, 'gap_cv': None}
    col = horizontal_mask[y0:y1, max(0, sx - 1):min(horizontal_mask.shape[1], sx + 2)]
    rows = np.flatnonzero(col.max(axis=1) > 0)
    if not len(rows):
        return {'rule_count': 0, 'rule_density': 0.0, 'gap_cv': None}
    # Collapse each thick raster rule into one center before measuring spacing.
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    centers = np.asarray([(run[0] + run[-1]) / 2 for run in runs], dtype=float)
    gaps = np.diff(centers)
    median_gap = float(np.median(gaps)) if len(gaps) else 0.0
    gap_cv = float(np.std(gaps) / median_gap) if median_gap > 0 else None
    span = max(1, y1 - y0)
    return {'rule_count': int(len(centers)), 'rule_density': float(len(centers) / span),
            'gap_cv': gap_cv}


def _is_table_rule_segment(metrics):
    return (metrics['rule_count'] >= TABLE_RULE_MIN_COUNT
            and metrics['rule_density'] >= TABLE_RULE_MIN_DENSITY
            and metrics['gap_cv'] is not None
            and metrics['gap_cv'] <= TABLE_RULE_MAX_GAP_CV)


def _cluster_segments(items, page_width):
    groups = []
    for item in sorted(items, key=lambda entry: entry['segment'][0]):
        x, a, b = item['segment']
        target = None
        for group in groups:
            for old in group:
                xx, aa, bb = old['segment']
                overlap = min(b, bb) - max(a, aa)
                min_length = min(b - a, bb - aa)
                same_shaft_fragment = (abs(x - xx) < 60 and
                    overlap > .25 * min_length)
                if (same_shaft_fragment or
                        (abs(x - xx) < .85 * page_width and overlap > .65 * min_length
                        and abs((a + b - aa - bb) / 2) < .4 * max(b - a, bb - aa))):
                    target = group
                    break
            if target is not None:
                break
        if target is None:
            groups.append([item])
        else:
            target.append(item)
    return groups


def _empty_result(code='PROFILE_NOT_FOUND', message='Профиль не подтверждён. Задайте ROI вручную'):
    return {'schema_version': '1.0.0', 'id': 'result-1', 'project_id': 'project-1', 'revision': 1,
            'view': 'automatic', 'calculation_status': 'ready',
            'created_at': datetime.now(timezone.utc).isoformat(), 'profiles': [], 'calibrations': [],
            'wells': [], 'issues': [{'id': 'no-profile', 'severity': 'error', 'code': code,
                                     'message': message, 'target_id': 'result-1'}]}


def _is_duplicate_well(well, existing):
    """Compare axes, independently of OCR number recognition."""
    try:
        x, top = well['axis'][0]
        _x2, bottom = well['axis'][-1]
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    for old in existing:
        try:
            ox, otop = old['axis'][0]
            _ox2, obottom = old['axis'][-1]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        overlap = min(bottom, obottom) - max(top, otop)
        if abs(x - ox) < 50 and overlap > .25 * min(bottom - top, obottom - otop):
            return True
    return False


def _remap_ids(node, mapping):
    if isinstance(node, dict):
        return {key: _remap_ids(value, mapping) for key, value in node.items()}
    if isinstance(node, list):
        return [_remap_ids(value, mapping) for value in node]
    if isinstance(node, str):
        return mapping.get(node, node)
    return node


def _prefix_ids(result, prefix):
    mapping = {}

    def collect(node):
        if isinstance(node, dict):
            value = node.get('id')
            if isinstance(value, str) and value != result.get('id'):
                mapping[value] = f'{prefix}-{value}'
            for child in node.values():
                collect(child)
        elif isinstance(node, list):
            for child in node:
                collect(child)

    collect(result)
    return mapping


def extract_document(rgb, engine, *, on_well=None, **options):
    """Extract OCR-confirmed profiles; isolate proposal failures and report them."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        return _empty_result('INVALID_IMAGE', 'Ожидалось непустое RGB-изображение'), [
            {'kind': 'profile_proposal', 'accepted': False, 'reason': 'invalid_or_empty_image'}]

    from .pipeline import extract
    proposals, rejected = _propose_profile_rois(rgb)
    combined = None
    diagnostics = [{'kind': 'profile_proposal', 'accepted': False, **item} for item in rejected]
    accepted = 0
    document_cache = options.get('document_cache')
    if document_cache is None:
        document_cache = {}
    for index, proposal in enumerate(proposals, start=1):
        if proposal['axis_columns'] > MAX_AXES_PER_PROPOSAL:
            diagnostics.append({'kind': 'profile_proposal', 'accepted': False, 'proposal': proposal,
                                'reason': 'too_many_axis_columns', 'limit': MAX_AXES_PER_PROPOSAL})
            continue
        try:
            call_options = dict(options)
            if on_well is not None:
                prior = [] if combined is None else combined['wells']

                def publish(partial):
                    if any(_is_duplicate_well(well, prior) for well in partial['wells']):
                        return
                    # Preview IDs remain distinct even if a previous ROI failed.
                    mapping = _prefix_ids(partial, f'preview-{index}')
                    on_well(_remap_ids(partial, mapping))

                call_options['on_well'] = publish
            call_options['ruler_panel_bbox'] = proposal.get('panel_bbox')
            call_options['document_cache'] = document_cache
            # Auto-ROI geometry supplies independent shaft columns. Restrict
            # OCR confirmation to those columns so table rules inside a large
            # profile bbox cannot become extra wells.
            segments=proposal.get('segments',[])
            grouped=[]
            for segment in sorted(segments,key=lambda item:item[0]):
                if not grouped or segment[0]-grouped[-1][-1][0]>60:
                    grouped.append([segment])
                else:
                    grouped[-1].append(segment)
            if grouped:
                call_options['axis_seeds']=[float(np.median([item[0] for item in group]))
                                            for group in grouped]
            result, detail = extract(rgb, proposal['bbox'], engine, **call_options)
        except Exception as exc:  # one malformed or difficult ROI must not abort the document
            diagnostics.append({'kind': 'profile_proposal', 'accepted': False, 'proposal': proposal,
                                'reason': 'extraction_error', 'error_type': type(exc).__name__,
                                'error': str(exc)})
            continue

        prior_wells = [] if combined is None else combined['wells']
        duplicates = {well.get('id') for well in result.get('wells', [])
                      if _is_duplicate_well(well, prior_wells)}
        result['wells'] = [well for well in result.get('wells', []) if well.get('id') not in duplicates]
        result['issues'] = [issue for issue in result.get('issues', [])
                            if issue.get('target_id') not in duplicates]
        detail = [item for item in detail if item.get('well_id') not in duplicates]
        if not result['wells']:
            diagnostics.append({'kind': 'profile_proposal', 'accepted': False, 'proposal': proposal,
                                'reason': 'no_unique_ocr_confirmed_wells',
                                'duplicate_wells_removed': sorted(duplicates)})
            continue

        accepted += 1
        mapping = _prefix_ids(result, f'auto-{accepted}')
        result = _remap_ids(result, mapping)
        detail = _remap_ids(detail, mapping)
        result['profiles'][0]['name'] = f'Разрез {accepted}'
        result['issues'].append({'id': f'auto-{accepted}-profile-review', 'severity': 'warning',
                                 'code': 'AUTO_PROFILE_REVIEW_REQUIRED',
                                 'message': 'Проверьте автоматически предложенную область профиля',
                                 'target_id': result['profiles'][0]['id']})
        if combined is None:
            combined = result
        else:
            for key in ('profiles', 'calibrations', 'wells', 'issues'):
                combined[key].extend(result[key])
        diagnostics.append({'kind': 'profile_proposal', 'accepted': True, 'proposal': proposal,
                            'profile_id': result['profiles'][0]['id']})
        for item in detail:
            if 'refined_axis' in item:
                item['profile_id'] = result['profiles'][0]['id']
        diagnostics.extend(detail)

    if combined is None:
        if not proposals:
            return _empty_result(), diagnostics
        combined = _empty_result()
    return combined, diagnostics
