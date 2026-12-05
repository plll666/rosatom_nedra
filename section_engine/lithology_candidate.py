"""Mask-aware OpenCV candidate from the lithology integration handoff.

Source: outputs/lithology_result/experiments/lithology_candidate/__init__.py.
Only the import location changed; scoring and thresholds are retained.
"""
from math import log

import cv2
import numpy as np

from .glyphs import components, glyph_distance

CONFIG = {"min_valid_fraction": .65, "min_valid_area": 1200, "min_glyphs": 2,
          "min_score": .67, "min_margin": .08, "match_distance": .065}


def _ink(image, valid):
    ink = 255 - cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink[(np.ptp(image, axis=2) > 62) | ~valid] = 0
    binary = (ink > 42).astype("uint8")
    for shape in ((1, 85), (85, 1)):
        lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones(shape, "uint8"))
        ink[lines > 0] = 0
    return ink


def _repeat_spacing(glyphs):
    if len(glyphs) < 4:
        return None
    boxes = np.array([glyph["bbox"] for glyph in glyphs])
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = (boxes[:, 2:] - boxes[:, :2]).max(axis=1)
    distance = np.linalg.norm(centers[:, None] - centers, axis=2)
    np.fill_diagonal(distance, np.inf)
    return float(np.median(distance.min(axis=1)) / np.median(sizes))


def _shape(glyph):
    y, x = np.nonzero(glyph["mask"])
    width, height = np.ptp(x) + 1, np.ptp(y) + 1
    aspect = width / height
    fill = len(x) / (width * height)
    if .64 <= aspect <= 1.55 and fill >= .45:
        return "dot"
    if aspect >= 7.5 and fill >= .53:
        return "dash"
    if 2.7 <= aspect < 8.0 and fill < .44:
        return "wave"
    return "other"


def prepare_catalog(catalog):
    entries = []
    for item in catalog["classes"]:
        motifs, spacings = [], []
        for template in item["loaded_templates"]:
            glyphs = components(np.pad(template, 5))
            for glyph in glyphs:
                if not any(glyph_distance(glyph, seen) < .043 for seen in motifs):
                    motifs.append(glyph)
            if glyphs and all(_shape(glyph) == "dot" for glyph in glyphs):
                spacing = _repeat_spacing(glyphs)
                if spacing is not None:
                    spacings.append(spacing)
        if motifs:
            entries.append({"class_id": item["class_id"], "description": item["description"],
                "motifs": motifs, "spacing": float(np.median(spacings)) if spacings else None,
                "shapes": [_shape(glyph) for glyph in motifs]})
    return {**catalog, "hatch_entries": entries}


def _score(query, shapes, entry, spacing):
    matrix = np.array([[glyph_distance(symbol, motif) if kind == other else .20
                       for motif, other in zip(entry["motifs"], entry["shapes"])]
                      for symbol, kind in zip(query, shapes)])
    nearest = matrix.min(axis=1)
    matched = nearest <= CONFIG["match_distance"]
    similarity = np.exp(-nearest / .070)
    fit = .45 * float(np.median(similarity)) + .55 * float(np.mean(similarity))
    support = float(np.mean(matched))
    motif_support = float(np.mean(matrix.min(axis=0) <= CONFIG["match_distance"]))
    score = (.52 * fit + .48 * support) * (.68 + .32 * motif_support)
    if spacing and entry["spacing"]:
        score -= .30 * min(1., abs(log(spacing / entry["spacing"])))
    evidence = [{"symbol_id": entry["class_id"], "bbox_xyxy": symbol["bbox"], "score": float(sim)}
                for symbol, sim, is_match in zip(query, similarity, matched) if is_match]
    return max(0., score), support, evidence


def classify_patch(image_bgr, catalog, valid_mask=None):
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR image")
    shape = image_bgr.shape[:2]
    valid = np.ones(shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    empty = {"status": "unknown", "class_id": None, "description": None, "score": 0.,
             "alternatives": [], "evidence": [], "warnings": []}
    if valid.shape != shape or valid.sum() < CONFIG["min_valid_area"] or valid.mean() < CONFIG["min_valid_fraction"]:
        return {**empty, "status": "needs_review", "warnings": ["insufficient_valid_area"]}
    query = components(_ink(image_bgr, valid), valid)
    if not query:
        return {**empty, "warnings": ["no_complete_glyphs"]}
    if "hatch_entries" not in catalog:
        catalog = prepare_catalog(catalog)
    shapes = [_shape(glyph) for glyph in query]
    spacing = _repeat_spacing(query) if all(kind == "dot" for kind in shapes) else None
    ranked = []
    for entry in catalog["hatch_entries"]:
        score, support, evidence = _score(query, shapes, entry, spacing)
        ranked.append(({"class_id": entry["class_id"], "description": entry["description"], "score": score}, support, evidence))
    if not ranked:
        return {**empty, "warnings": ["empty_catalog"]}
    ranked.sort(key=lambda item: (-item[0]["score"], item[0]["class_id"]))
    best, support, evidence = ranked[0]
    margin = best["score"] - (ranked[1][0]["score"] if len(ranked) > 1 else 0.)
    accepted = (len(query) >= CONFIG["min_glyphs"] and support >= .70
                and best["score"] >= CONFIG["min_score"] and margin >= CONFIG["min_margin"])
    warning = "insufficient_complete_glyphs" if len(query) < CONFIG["min_glyphs"] else "ambiguous_glyph_distribution"
    return {"status": "ok" if accepted else "needs_review", "class_id": best["class_id"] if accepted else None,
        "description": best["description"] if accepted else None, "score": best["score"],
        "alternatives": [item[0] for item in ranked[:3]], "evidence": evidence,
        "warnings": [] if accepted else [warning]}
