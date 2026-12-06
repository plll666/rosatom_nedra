"""Image-only contextual evidence for contacts; no reference depths or rock labels."""
from __future__ import annotations

import cv2
import numpy as np

from .layers import boundary_y, contact_is_selected


def attach_boundary_paths(contacts, chains):
    """Keep path provenance after detector fusion without moving contact points.

    A path may interpolate an occlusion. Observed ranges/centers remain separate
    so downstream sampling cannot mistake every point for observed ink.
    """
    by_id = {chain['id']: chain for chain in chains}
    for contact in contacts:
        ids = list(dict.fromkeys([contact.get('chain_id'), *contact.get('supporting_chain_ids', [])]))
        candidates = []
        x, y = contact['point_px']
        for key in ids:
            chain = by_id.get(key)
            if chain is None:
                continue
            path = chain.get('path_px') or chain.get('points_px')
            if not path or len(path) < 2:
                continue
            points = np.asarray(path, float)
            if not points[0, 0] <= x <= points[-1, 0]:
                continue
            error = abs(float(np.interp(x, points[:, 0], points[:, 1]))-y)
            # Fusion may associate two edges of a thick stroke, but it must not
            # silently attach a distant contour to the retained intersection.
            if error > 7.5:
                continue
            span = float(points[-1, 0]-points[0, 0])
            candidates.append((error, -span, key, chain, path))
        if candidates:
            _, _, key, chain, path = min(candidates, key=lambda item: item[:3])
            contact['boundary_path_px'] = path
            contact['boundary_path_chain_id'] = key
            contact['boundary_path_source'] = 'detected_chain_with_interpolated_gaps'
            contact.pop('boundary_path_observed_x_ranges', None)
            contact.pop('boundary_path_observed_centers_px', None)
            if chain.get('observed_x_ranges'):
                contact['boundary_path_observed_x_ranges'] = chain['observed_x_ranges']
            elif chain.get('points_px'):
                contact['boundary_path_observed_centers_px'] = chain['points_px']
        else:
            for kind in ('dotted_evidence', 'dashed_evidence'):
                centers = contact.get(kind, {}).get('observed_centers_px')
                if centers:
                    contact['boundary_path_px'] = centers
                    contact['boundary_path_observed_centers_px'] = centers
                    contact['boundary_path_source'] = 'observed_centers_with_interpolated_gaps'
                    break


def _descriptor(gray):
    ink = (255-gray.astype(np.float32))/255
    gx = cv2.Sobel(ink, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ink, cv2.CV_32F, 0, 1, ksize=3)
    angle = (np.arctan2(gy, gx)+np.pi) % np.pi
    strength = np.hypot(gx, gy)
    hist, _ = np.histogram(angle, bins=8, range=(0, np.pi), weights=strength)
    hist = hist/(hist.sum()+1e-6)
    return float(np.mean(ink > .17)), hist


def _side_context(rgb, contact, xs, strip_height):
    h, w = rgb.shape[:2]
    xs = xs[(xs >= 0) & (xs < w)]
    if len(xs) < 35:
        return None
    ys = boundary_y(contact, xs.astype(float), contact['point_px'])
    distances = np.arange(4, 4+strip_height)
    top = np.rint(ys[None, :]-distances[:, None]).astype(int)
    bottom = np.rint(ys[None, :]+distances[:, None]).astype(int)
    good = (top.min(axis=0) >= 0) & (bottom.max(axis=0) < h)
    if good.sum() < 35:
        return None
    xs, top, bottom, ys = xs[good], top[:, good], bottom[:, good], ys[good]
    def strip(yy):
        image = rgb[yy, xs[None, :]].copy()
        image[np.ptp(image.astype(np.int16), axis=2) > 62] = 255
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    a, ah = _descriptor(strip(top))
    b, bh = _descriptor(strip(bottom))
    # Both density and orientation are evidence; absolute contrast is not a
    # rock name. Equal hatching is allowed across genuine geological contacts.
    contrast = .5*float(np.abs(ah-bh).sum()) + min(1., 3*abs(a-b))
    offsets = np.arange(-2, 3)
    yi = np.rint(ys[None, :]+offsets[:, None]).astype(int)
    yi = np.clip(yi, 0, h-1)
    pixels = rgb[yi, xs[None, :]]
    dark = (pixels.mean(axis=2) < 230) & (np.ptp(pixels.astype(np.int16), axis=2) <= 40)
    return dict(texture_contrast=contrast, ink_density_above=a, ink_density_below=b,
                neutral_continuation=float(dark.any(axis=0).mean()), samples=len(xs))


def refine_contact_selection(rgb, contacts, rejected=None):
    """Reconsider only weak geometry; preserve long supported same-rock contacts."""
    ys = [contact['point_px'][1] for contact in contacts if not contact.get('reference_line')]
    for contact in contacts:
        if contact.get('reference_line') or contact.get('color_rejected'):
            continue
        x, y = contact['point_px']
        gaps = [abs(y-other) for other in ys if abs(y-other) > 3]
        strip_height = max(3, min(18, int(min(gaps)*.3))) if gaps else 18
        sides = {side: _side_context(rgb, contact, np.arange(round(x+a), round(x+b)), strip_height)
                 for side, a, b in [('L', -160, -30), ('R', 30, 160)]}
        usable = [side for side in sides.values() if side is not None]
        if not usable:
            continue
        segments = contact.get('segments', []) + contact.get('supporting_segments', [])
        spans = [abs(s['segment'][1][0]-s['segment'][0][0]) for s in segments if s.get('segment')]
        max_span = max(spans, default=0.)
        contrast = min(side['texture_contrast'] for side in usable)
        continuation = min(side['neutral_continuation'] for side in usable)
        selected = contact_is_selected(contact)
        action = 'preserve'
        # Failure of all three checks is needed: short one-sided stroke, no
        # texture transition on either side, no continuation near the shaft.
        if (selected and contact.get('support') == 'one_sided' and max_span < 160
                and len(usable) == 2 and max(s['texture_contrast'] for s in usable) < .08
                and max(s['neutral_continuation'] for s in usable) < .3):
            contact['selected_for_layers'] = False
            action = 'reject_weak_isolated_stroke'
        elif (not selected and len(usable) == 2 and max_span >= 150
              and contrast >= .32 and continuation >= .65):
            contact['selected_for_layers'] = True
            action = 'recover_supported_texture_transition'
        contact['context_evidence'] = dict(sides=sides, strip_height_px=strip_height,
            max_segment_span_px=float(max_span), action=action,
            ranking_score=float(.5*continuation + .3*min(1., contrast) + .2*min(1., max_span/220)))
        if rejected is not None and action == 'reject_weak_isolated_stroke':
            rejected.append(dict(reason=action, point_px=contact['point_px'], evidence=contact['context_evidence']))
    return contacts
