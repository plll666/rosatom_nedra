"""Three family refinements from outputs/lithology_refinement/motifs.py.

Ported from the handoff without changing the motif rules or thresholds.
"""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

FAMILIES = {
    "sand": {"fine_sand", "mixed_grain_sand", "clayey_sand", "silty_sand", "gritty_sand"},
    "basalt": {"dense_basalt", "coarse_porous_basalt", "fine_porous_basalt", "mesozoic_basalt"},
    "granite": {"leucocratic_granite", "biotite_granite"},
}
SAND_MARKS = {"triangle": "gritty_sand", "wave": "clayey_sand", "dash": "silty_sand"}


@dataclass
class Mark:
    x: int
    y: int
    ink: np.ndarray

    @property
    def height(self):
        return self.ink.shape[0]

    @property
    def width(self):
        return self.ink.shape[1]

    def box(self):
        return [self.x, self.y, self.x + self.width, self.y + self.height]

    def center(self):
        return self.x + self.width / 2, self.y + self.height / 2


def components(binary, join=1):
    grouped = binary if join == 1 else cv2.dilate(binary, np.ones((join, join), np.uint8))
    _, labels, regions, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    marks = []
    for i, (x, y, w, h, area) in enumerate(regions[1:], 1):
        if area < 4 or max(w, h) > 100:
            continue
        marked = binary[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == i)
        dx, dy, width, height = cv2.boundingRect(marked)
        x, y = int(x + dx), int(y + dy)
        if x < 1 or y < 1 or x + width >= binary.shape[1] or y + height >= binary.shape[0]:
            continue
        marks.append(Mark(x, y, marked[dy:dy + height, dx:dx + width]))
    return marks


def contour_parts(mark):
    contours, hierarchy = cv2.findContours(mark.ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    external = [c for c, h in zip(contours, hierarchy[0]) if h[3] == -1]
    holes = [c for c, h in zip(contours, hierarchy[0]) if h[3] != -1]
    return max(external, key=cv2.contourArea), holes


def dots(mark):
    return 3 <= min(mark.width, mark.height) <= max(mark.width, mark.height) <= 10 and mark.ink.mean() >= .55


def sand_mark(mark):
    w, h = mark.width, mark.height
    if 11 <= w <= 30 and 10 <= h <= 33 and .68 <= w / h <= 1.55:
        outer, holes = contour_parts(mark)
        polygon = cv2.approxPolyDP(outer, .075 * cv2.arcLength(outer, True), True)
        if len(polygon) == 3 and any(cv2.contourArea(c) >= .065 * w * h for c in holes):
            return "triangle"
    if 15 <= w <= 65 and w / h >= 7.5 and mark.ink.mean() >= .55:
        y, x = np.nonzero(mark.ink)
        if abs(np.polyfit(x, y, 1)[0]) <= .12:
            return "dash"
    if 20 <= w <= 60 and 3 <= w / h <= 7.2 and .12 <= mark.ink.mean() <= .45:
        centers = [(np.flatnonzero(mark.ink[:, i]).mean(), i) for i in range(w) if mark.ink[:, i].any()]
        if len(centers) < .85 * w:
            return None
        ys, xs = np.array(centers).T
        chord = np.interp(xs, [xs[0], xs[-1]], [ys[0], ys[-1]])
        deviations = ys - chord
        if deviations.min() <= -.14 * h and deviations.max() >= .14 * h:
            return "wave"
    return None


def sand_evidence(marks):
    dot_marks = [m for m in marks if dots(m)]
    if len(dot_marks) < 5:
        return None, {}
    found = {key: [] for key in SAND_MARKS}
    for mark in marks:
        kind = sand_mark(mark)
        if kind:
            found[kind].append(mark.box())
    distinct = [key for key, boxes in found.items() if len(boxes) >= (1 if key == "triangle" else 2)]
    return (SAND_MARKS[distinct[0]] if len(distinct) == 1 else None, {"dots": len(dot_marks), **found})


def corner(mark):
    w, h = mark.width, mark.height
    if not (12 <= w <= 59 and 14 <= h <= 68 and .55 <= w / h <= 1.15):
        return None
    arm = max(2, round(min(w, h) * .16))
    black = mark.ink.astype(bool)
    left, top, bottom = black[:, :arm], black[:arm, :], black[-arm:, :]
    if left.any(axis=1).mean() < .83:
        return None
    for name, horizontal, opposite in (("upper", top, bottom), ("lower", bottom, top)):
        if horizontal.any(axis=0).mean() >= .80 and opposite.any(axis=0).mean() <= .40:
            inner = black[arm:, arm:] if name == "upper" else black[:-arm, arm:]
            if inner.sum() <= .16 * black.sum():
                return name
    return None


def circle(mark):
    w, h = mark.width, mark.height
    if not (4 <= w <= 17 and 4 <= h <= 17 and .72 <= w / h <= 1.38):
        return None
    outer, holes = contour_parts(mark)
    perimeter = cv2.arcLength(outer, True)
    if 4 * np.pi * cv2.contourArea(outer) / max(1., perimeter ** 2) < .60:
        return None
    if any(cv2.contourArea(hole) >= 2 for hole in holes):
        return "hollow"
    return "filled" if mark.ink.mean() >= .72 else None


def basalt_evidence(marks, valid):
    circles = [(mark, kind) for mark in marks if (kind := circle(mark))]
    votes = []
    height, width = valid.shape
    for mark in marks:
        orientation = corner(mark)
        if orientation is None:
            continue
        if orientation == "lower":
            votes.append(("mesozoic_basalt", mark.box(), None))
            continue
        x1, x2 = round(mark.x + .48 * mark.width), round(mark.x + 1.50 * mark.width)
        y1, y2 = round(mark.y + .58 * mark.height), round(mark.y + 1.12 * mark.height)
        if x2 > width or y2 > height or valid[y1:y2, x1:x2].mean() < .90:
            continue
        near = [(symbol, kind) for symbol, kind in circles
                if x1 <= symbol.center()[0] <= x2 and y1 <= symbol.center()[1] <= y2]
        if len(near) > 1:
            continue
        if near:
            symbol, kind = near[0]
            votes.append(("coarse_porous_basalt" if kind == "hollow" else "fine_porous_basalt", mark.box(), symbol.box()))
        else:
            votes.append(("dense_basalt", mark.box(), None))
    return majority(votes), {"corner_votes": votes}


def granite_cross(mark):
    w, h = mark.width, mark.height
    if not (17 <= w <= 70 and 17 <= h <= 70 and .74 <= w / h <= 1.36):
        return None
    black = mark.ink.astype(bool)
    cx, cy = int(black.sum(axis=0).argmax()), int(black.sum(axis=1).argmax())
    if not (.34 * w <= cx <= .66 * w and .34 * h <= cy <= .66 * h):
        return None
    stroke = max(1, round(min(w, h) * .065))
    horizontal = black[cy-stroke:cy+stroke+1, :].any(axis=0)
    vertical = black[:, cx-stroke:cx+stroke+1].any(axis=1)
    arms = (horizontal[:cx-stroke], horizontal[cx+stroke+1:], vertical[:cy-stroke], vertical[cy+stroke+1:])
    if min(arm.mean() for arm in arms) < .74:
        return None
    explained = black[cy-stroke:cy+stroke+1, :].sum() + black[:, cx-stroke:cx+stroke+1].sum()
    center = black[cy-stroke:cy+stroke+1, cx-stroke:cx+stroke+1]
    if explained - center.sum() < .88 * black.sum():
        return None
    filled = bool(horizontal[cx] and vertical[cy] and black[max(0, cy-1):cy+2, max(0, cx-1):cx+2].sum() >= 3)
    return "biotite_granite" if filled else "leucocratic_granite"


def granite_evidence(binary):
    votes = [(clazz, mark.box()) for mark in components(binary, join=9) if (clazz := granite_cross(mark))]
    return majority(votes), {"cross_votes": votes}


def majority(votes):
    ranking = Counter(vote[0] for vote in votes).most_common(1)
    if ranking:
        label, count = ranking[0]
        if count >= 2 and count >= .70 * len(votes):
            return label
    return None


def refine(image, valid, prior_class, shortlist, allowed, enabled=None):
    family = next((name for name, classes in FAMILIES.items() if prior_class in classes), None)
    if family is None or (enabled is not None and family not in enabled):
        return prior_class, {"family": family, "override": False}
    binary = ((image < 218) & valid).astype("uint8")
    if family == "granite":
        proposal, evidence = granite_evidence(binary)
    else:
        marks = components(binary)
        proposal, evidence = sand_evidence(marks) if family == "sand" else basalt_evidence(marks, valid)
    accepted = proposal if proposal in allowed else None
    return accepted or prior_class, {"family": family, "override": bool(accepted and accepted != prior_class),
        "proposal": proposal, "in_shortlist": proposal in shortlist, **evidence}
