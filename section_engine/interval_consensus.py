"""Common top-three CLS/dense hypothesis, preserving independent window votes."""
from __future__ import annotations

from copy import deepcopy

from .patch_voting import aggregate_reports

PARAMETERS = dict(top_k=3, min_layer_score=.45, min_layer_margin=.05,
                  minimum_support_windows=2, minimum_support_weight_fraction=.55)


def window_evidence(report, top_k=3):
    candidate = report.get('candidate') or {}
    if candidate.get('status') == 'ok' and candidate.get('class_id'):
        cid = candidate['class_id']
        return {cid: 1.}, {cid}
    views = [report.get('baseline_alternatives', []), report.get('dense_alternatives', [])]
    positions = [{row['class_id']: rank for rank, row in enumerate(view, 1)} for view in views]
    classes = set().union(*(set(view) for view in positions))
    scores = {cid: sum(1/(2+view[cid]) if cid in view else 0. for view in positions)/(2/3) for cid in classes}
    support = {cid for cid in classes if all(cid in view and view[cid] <= top_k for view in positions)}
    return scores, support


def consensus(reports, patches):
    before = deepcopy(reports)
    aggregate_reports(before, patches, quality_voting=True)
    evidence = [window_evidence(report) for report in before]
    selected = [index for index, report in enumerate(before) if report['vote_eligible']]
    weights = {index: before[index]['patch_quality']['weight'] for index in selected}
    total = sum(weights.values())
    classes = set().union(*(set(row[0]) for row in evidence)) if evidence else set()
    ranking = []
    for cid in classes:
        supported = [index for index in selected if cid in evidence[index][1]]
        weight = sum(weights[index] for index in supported)
        ranking.append(dict(class_id=cid,
            score=sum(weights[index]*evidence[index][0].get(cid, 0.) for index in selected)/max(total, 1e-12),
            support_windows=len(supported), support_weight=weight, total_weight=total))
    ranking.sort(key=lambda row: (-row['score'], row['class_id']))
    best = ranking[0] if ranking else {}
    margin = best.get('score', 0.)-(ranking[1]['score'] if len(ranking) > 1 else 0.)
    accepted = bool(best and best['score'] >= PARAMETERS['min_layer_score']
        and margin >= PARAMETERS['min_layer_margin']
        and best['support_windows'] >= PARAMETERS['minimum_support_windows']
        and best['support_weight'] > PARAMETERS['minimum_support_weight_fraction']*total)
    winner = best.get('class_id') if accepted else None
    after = []
    for index, report in enumerate(before):
        row = deepcopy(report)
        chosen = winner if winner in evidence[index][1] else None
        row.update(class_id=chosen, description=None, status='needs_review' if chosen else 'unknown',
            method='layer_rank_consensus', source_window_class_id=report['class_id'],
            layer_hypothesis=winner, layer_hypothesis_accepted=accepted, layer_hypothesis_margin=margin,
            layer_hypothesis_ranking=ranking[:5], shortlist_support=sorted(evidence[index][1]))
        after.append(row)
    summary = aggregate_reports(after, patches, quality_voting=True)
    return after, summary
