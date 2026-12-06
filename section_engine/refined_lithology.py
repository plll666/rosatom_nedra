"""Recipe 37: CLS/dense fusion → whole-layer graph fallback → rank consensus.

All stages use fresh native windows and the explicitly selected legend. Accepted
layers are protected; recognizers and model views cannot multiply window votes.
"""
from __future__ import annotations

from collections import defaultdict
from time import perf_counter

import cv2

from .dense_lithology import DenseMatcher
from .interval_consensus import consensus
from .lithology_candidate import classify_patch
from .lithology_cascade import APPENDIX23_NAMES, LithologyCascade
from .lithology_motifs import refine
from .patch_voting import aggregate_reports
from .stroke_graph import StrokeGraphMatcher


def fuse_rankings(first, second):
    scores = defaultdict(float)
    for ranking in (first, second):
        for rank, row in enumerate(ranking[:5], 1):
            scores[row['class_id']] += 1/(2+rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def select_interval(primary, patches, graph_predict):
    """Replace an abstaining layer as a whole, never pool recognizer votes."""
    summary = aggregate_reports(primary, patches, quality_voting=True)
    if summary['accepted']:
        return primary, summary, 'primary'
    graph = graph_predict()
    graph_summary = aggregate_reports(graph, patches, quality_voting=True)
    if graph_summary['accepted']:
        return graph, graph_summary, 'graph'
    shared, shared_summary = consensus(primary, patches)
    if shared_summary['accepted']:
        return shared, shared_summary, 'consensus'
    return primary, summary, 'primary'


class RefinedLithology:
    def __init__(self, model_dir, *, threads=2, batch_size=12):
        self.cascade = LithologyCascade(model_dir, threads=threads, batch_size=batch_size)
        self.catalogs, self.layer_summaries = {}, {}
        self.stats = self.cascade.stats
        self.info = dict(self.cascade.info, method='cls_dense_graph_top3_supplement', recipe=37)

    def prepare(self, catalog):
        key = catalog['legend_id']
        if key not in self.catalogs:
            prepared, prototypes = self.cascade.prepare(catalog)
            self.catalogs[key] = prepared, prototypes, DenseMatcher(catalog, self.cascade), StrokeGraphMatcher(catalog)
        return self.catalogs[key]

    def classify_layer(self, rgb, well, layer, patches, catalog):
        if not patches:
            self.layer_summaries[layer['id']] = aggregate_reports([], [], quality_voting=True)
            return []
        started = perf_counter()
        prepared, prototypes, dense, graph = self.prepare(catalog)
        by_id = {item['class_id']: item for item in catalog['classes']}
        names = APPENDIX23_NAMES if catalog['legend_id'] == 'appendix-23' else {}
        inverse = {names.get(key, key): key for key in by_id}
        images = {}
        for index, patch in enumerate(patches):
            gray = cv2.cvtColor(patch['image_rgb'], cv2.COLOR_RGB2GRAY)
            gray[patch['valid_mask'] == 0] = 255
            images[index] = gray, patch['valid_mask'] > 0
        vectors = self.cascade.embed({key: image[0] for key, image in images.items()})
        local_vectors = dense.extract(images)
        reports = []
        for index, patch in enumerate(patches):
            gray, valid = images[index]
            candidate = classify_patch(cv2.cvtColor(patch['image_rgb'], cv2.COLOR_RGB2BGR), prepared, patch['valid_mask'])
            cls = self.cascade.rank(index, vectors, catalog, prototypes)
            local = dense.rank(index, local_vectors)
            fused = [dict(class_id=cid, description=by_id[cid]['description'], score=score)
                     for cid, score in fuse_rankings(cls, local)]
            use_opencv = candidate['status'] == 'ok'
            ranking = cls if use_opencv else fused
            prior = candidate['class_id'] if use_opencv else fused[0]['class_id'] if fused else None
            chosen, details = refine(gray, valid, names.get(prior, prior),
                [names.get(row['class_id'], row['class_id']) for row in ranking[:3]], set(inverse))
            chosen = inverse.get(chosen)
            reports.append(dict(bbox=patch['bbox'], side=patch.get('key', patch['side']),
                valid_fraction=patch['valid_fraction'], candidate=candidate,
                class_id=chosen, description=by_id[chosen]['description'] if chosen else None,
                status='needs_review' if chosen else 'unknown', prior_class_id=prior,
                score=candidate['score'] if use_opencv else ranking[0]['score'] if ranking else 0.,
                alternatives=ranking[:5], baseline_alternatives=cls[:5], dense_alternatives=local[:5],
                fusion_alternatives=fused, refinement=details,
                method='opencv_candidate' if use_opencv else 'dinov2_cls_dense_rank_fusion',
                evidence=candidate['evidence'] if use_opencv else [],
                warnings=[] if chosen else ['no_visible_hatch_tiles']))
        reports, summary, selected = select_interval(reports, patches, lambda: [
            graph.classify(*images[index], patch) for index, patch in enumerate(patches)])
        for report in reports:
            report['description'] = by_id[report['class_id']]['description'] if report['class_id'] else None
        self.layer_summaries[layer['id']] = dict(summary, selected_recognizer=selected)
        self.stats[selected+'_layers'] += 1
        winner = summary['class_id']
        evidence = [dict(image_id=well['image_id'], bbox=report['bbox'], point=None,
            method='cls_dense_graph_top3_'+selected+'_quality_majority',
            raw_text=by_id[winner]['description'], inferred=True)
            for report in reports if winner and report['class_id'] == winner and report['vote_eligible']]
        for name, value in (('lithology_code', winner),
                            ('lithology_description', by_id[winner]['description'] if winner else None)):
            layer[name].update(value=value, status='needs_review' if value else 'missing', confidence=None, evidence=evidence)
        self.stats['classification_seconds'] += perf_counter()-started
        return reports
