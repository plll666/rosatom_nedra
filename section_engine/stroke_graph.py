"""Legend matching with skeleton topology and node layout; no learned weights."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PARAMETERS = dict(ink_threshold=218, group_join_px=7, min_group_ink=7,
    max_group_extent_px=100, min_visible_neighbourhood=.95,
    normalization_extent_px=52, canvas_px=64, max_thinning_iterations=100,
    distance_weights=dict(topology=.45, nodes=.35, orientation=.10, projection=.10),
    motif_dedup_distance=.025, match_distance=.22, similarity_decay=.18,
    min_score=.70, min_margin=.08, min_query_support=.70,
    min_template_support=.75, min_complete_groups=2)


def neighbourhood(binary):
    image = np.pad(binary, 1)
    return [image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
            image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2]]


def thin(binary):
    image = np.asarray(binary, bool).copy()
    for _ in range(PARAMETERS['max_thinning_iterations']):
        changed = False
        for phase in (0, 1):
            around = neighbourhood(image)
            total = np.stack(around).sum(axis=0)
            transitions = sum((~around[i]) & around[(i+1) % 8] for i in range(8))
            north, east, south, west = around[0], around[2], around[4], around[6]
            protected = ((north & east & south) | (east & south & west)) if phase == 0 else (
                (north & east & west) | (north & south & west))
            removed = image & (total >= 2) & (total <= 6) & (transitions == 1) & ~protected
            if removed.any():
                image[removed] = False
                changed = True
        if not changed:
            return image
    raise RuntimeError('Skeleton thinning did not converge')


def centers(binary):
    _, _, _, points = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return points[1:] / PARAMETERS['canvas_px']


def describe(binary, box=None):
    h, w = binary.shape
    factor = PARAMETERS['normalization_extent_px'] / max(h, w)
    nw, nh = max(1, round(w*factor)), max(1, round(h*factor))
    mask = np.zeros((64, 64), np.uint8)
    y, x = (64-nh)//2, (64-nw)//2
    mask[y:y+nh, x:x+nw] = cv2.resize(binary.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    skeleton = thin(mask)
    around = neighbourhood(skeleton)
    crossing = sum((~around[i]) & around[(i+1) % 8] for i in range(8))
    isolated = skeleton & (np.stack(around).sum(axis=0) == 0)
    nodes = [centers(isolated), centers(skeleton & (crossing == 1)), centers(skeleton & (crossing >= 3))]
    nodes = [points[np.linspace(0, len(points)-1, 32, dtype=int)] if len(points) > 32 else points for points in nodes]
    count = cv2.connectedComponents(mask, connectivity=8)[0]-1
    _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = int(sum(record[3] >= 0 for record in hierarchy[0])) if hierarchy is not None else 0
    topology = np.array([count, holes, *[len(points) for points in nodes]], float)
    orientation = np.array([np.count_nonzero(skeleton[:, :-1] & skeleton[:, 1:]),
        np.count_nonzero(skeleton[:-1, :-1] & skeleton[1:, 1:]),
        np.count_nonzero(skeleton[:-1] & skeleton[1:]),
        np.count_nonzero(skeleton[:-1, 1:] & skeleton[1:, :-1])], float)
    orientation /= max(1., orientation.sum())
    projection = np.r_[mask.sum(axis=0).reshape(8, 8).sum(axis=1),
                       mask.sum(axis=1).reshape(8, 8).sum(axis=1)].astype(float)
    projection /= max(1., projection.sum())
    return dict(topology=topology, nodes=nodes, orientation=orientation,
                projection=projection, bbox=box, area=int(np.count_nonzero(binary)))


def groups(gray, valid):
    binary = ((gray < PARAMETERS['ink_threshold']) & valid).astype(np.uint8)
    grouped = cv2.dilate(binary, np.ones((PARAMETERS['group_join_px'],)*2, np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    found = []
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        sample = binary[y:y+h, x:x+w] & (labels[y:y+h, x:x+w] == label)
        if sample.sum() < PARAMETERS['min_group_ink']:
            continue
        dx, dy, ww, hh = cv2.boundingRect(sample)
        a, b, c, d = x+dx, y+dy, x+dx+ww, y+dy+hh
        if max(ww, hh) > PARAMETERS['max_group_extent_px']:
            continue
        mx, my = max(2, round(.35*ww)), max(2, round(.20*hh))
        if a-mx < 0 or b-my < 0 or c+mx > valid.shape[1] or d+my > valid.shape[0]:
            continue
        if valid[b-my:d+my, a-mx:c+mx].mean() < PARAMETERS['min_visible_neighbourhood']:
            continue
        found.append(describe(sample[dy:dy+hh, dx:dx+ww], [int(a), int(b), int(c), int(d)]))
    return found


def node_distance(first, second):
    size = max(len(first), len(second))
    if not size:
        return 0.
    costs = np.ones((size, size))
    if len(first) and len(second):
        costs[:len(first), :len(second)] = np.minimum(1., np.linalg.norm(first[:, None]-second[None, :], axis=2))
    rows, columns = linear_sum_assignment(costs)
    return float(costs[rows, columns].mean())


def distance(first, second):
    topology = float(np.minimum(1., abs(np.log1p(first['topology'])-np.log1p(second['topology']))).mean())
    nodes = float(np.mean([node_distance(a, b) for a, b in zip(first['nodes'], second['nodes'], strict=True)]))
    orientation = float(abs(first['orientation']-second['orientation']).sum()/2)
    projection = float(abs(first['projection']-second['projection']).sum()/2)
    weights = PARAMETERS['distance_weights']
    return (weights['topology']*topology + weights['nodes']*nodes
            + weights['orientation']*orientation + weights['projection']*projection)


class StrokeGraphMatcher:
    def __init__(self, catalog):
        self.entries = []
        for item in catalog['classes']:
            motifs = []
            for source in item['loaded_templates']:
                gray = np.pad(255-source, 32, constant_values=255)
                for graph in groups(gray, np.ones(gray.shape, bool)):
                    if not any(distance(graph, seen) < PARAMETERS['motif_dedup_distance'] for seen in motifs):
                        motifs.append(graph)
            if motifs:
                self.entries.append(dict(class_id=item['class_id'], description=item['description'], motifs=motifs))

    def rank(self, gray, valid):
        query = groups(gray, valid)
        if not query:
            return []
        weights = np.sqrt(np.minimum([graph['area'] for graph in query], 150))
        ranking = []
        for entry in self.entries:
            costs = np.array([[distance(q, t) for t in entry['motifs']] for q in query])
            near = costs.min(axis=1)
            support = float(np.average(near <= PARAMETERS['match_distance'], weights=weights))
            template_support = float((costs.min(axis=0) <= PARAMETERS['match_distance']).mean())
            fit = float(np.average(np.exp(-near/PARAMETERS['similarity_decay']), weights=weights))
            score = (.6*fit+.4*support)*(.5+.5*template_support)
            ranking.append(dict(class_id=entry['class_id'], description=entry['description'], score=score,
                support=support, template_support=template_support, groups=len(query),
                matched_groups=int((near <= PARAMETERS['match_distance']).sum())))
        return sorted(ranking, key=lambda row: (-row['score'], row['class_id']))

    def classify(self, gray, valid, patch):
        ranking = self.rank(gray, valid)
        best = ranking[0] if ranking else {}
        margin = best.get('score', 0.)-(ranking[1]['score'] if len(ranking) > 1 else 0.)
        accepted = bool(ranking and best['score'] >= PARAMETERS['min_score']
            and margin >= PARAMETERS['min_margin'] and best['support'] >= PARAMETERS['min_query_support']
            and best['template_support'] >= PARAMETERS['min_template_support']
            and best['matched_groups'] >= PARAMETERS['min_complete_groups'])
        return dict(bbox=patch['bbox'], side=patch['side'], valid_fraction=patch['valid_fraction'],
            class_id=best.get('class_id') if accepted else None,
            description=best.get('description') if accepted else None, score=best.get('score', 0.),
            method='skeleton_graph_legend_matching', status='needs_review' if accepted else 'unknown',
            alternatives=ranking[:5], graph_margin=margin, graph_accepted=accepted, refinement=None,
            evidence=[], warnings=[] if accepted else ['ambiguous_or_incomplete_stroke_graphs'])
