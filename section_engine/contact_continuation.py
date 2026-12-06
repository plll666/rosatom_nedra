"""Conservative local verification of distant one-sided extrapolations.

A missing line is negative evidence only when both near-shaft views are visible.
The test checks local geometric evidence; it does not assign geological meaning.
"""
from __future__ import annotations

import cv2
import numpy as np

from .layers import boundary_y, contact_is_selected

PARAMETERS = dict(near_px=24, far_px=110, min_source_gap_px=64,
                  corridor_px=14, min_component_span_px=30, max_residual_p90_px=4.,
                  max_slope_difference=.35, min_visible_fraction=.8,
                  min_visible_columns=50, shaft_margin_px=16)


def _source_gap(contact):
    x=contact['point_px'][0]
    segments=contact.get('segments',[])+contact.get('supporting_segments',[])
    gaps=[]
    for source in segments:
        segment=source.get('segment')
        if not segment:continue
        a,b=sorted([segment[0][0],segment[1][0]])
        gaps.append(max(a-x,x-b,0.))
    return min(gaps) if gaps else None


def _side_evidence(rgb,contact,side,owner_axis,wells,exclude_boxes,roi):
    x,y=contact['point_px'];near,far=PARAMETERS['near_px'],PARAMETERS['far_px']
    a,b=(-far,-near) if side=='L' else (near,far)
    xa,xb=max(0,roi[0],int(round(x+a))),min(rgb.shape[1],roi[2],int(round(x+b)))
    if xb-xa<PARAMETERS['min_visible_columns']:
        return dict(visible=False,reason='near_view_outside_roi',components=[])
    xs=np.arange(xa,xb);ys=boundary_y(contact,xs.astype(float),contact['point_px'])
    radius=PARAMETERS['corridor_px']
    ya,yb=max(0,roi[1],int(np.floor(ys.min()-radius-2))),min(rgb.shape[0],roi[3],int(np.ceil(ys.max()+radius+3)))
    if yb<=ya:
        return dict(visible=False,reason='near_view_outside_roi',components=[])
    image=rgb[ya:yb,xa:xb];yy,xx=np.mgrid[ya:yb,xa:xb]
    chroma=np.ptp(image.astype(np.int16),axis=2)
    occluded=chroma>40
    for well in wells:
        a,b=np.asarray(well['axis'],float)[[0,-1]]
        if b[1]<=a[1]:continue
        wx=a[0]+(yy-a[1])*(b[0]-a[0])/(b[1]-a[1])
        occluded|=(abs(xx-wx)<PARAMETERS['shaft_margin_px'])&(yy>=a[1])&(yy<=b[1])
    for x0,y0,x1,y1 in exclude_boxes:
        occluded|=(xx>=x0-2)&(xx<x1+2)&(yy>=y0-2)&(yy<y1+2)
    central=abs(yy-ys)<=3
    covered=central.sum(axis=0)>=5
    visible=covered & ~np.any(occluded&central,axis=0)
    enough=int(visible.sum())>=PARAMETERS['min_visible_columns'] and float(visible.mean())>=PARAMETERS['min_visible_fraction']
    if not enough:
        return dict(visible=False,reason='occluded_near_view',visible_columns=int(visible.sum()),
                    visible_fraction=float(visible.mean()),components=[])
    within=(abs(yy-ys)<=radius)&~occluded
    ink=((image.mean(axis=2)<230)&within).astype(np.uint8)
    _,labels,stats,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    expected=float(np.median(np.diff(ys)))
    fits=[]
    for label,(a,b,width,height,area) in enumerate(stats[1:],1):
        if width<PARAMETERS['min_component_span_px']:continue
        iy,ix=np.nonzero(labels==label);fx,fy=ix+xa,iy+ya
        vx,vy,px,py=cv2.fitLine(np.column_stack([fx,fy]).astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
        if abs(vx)<.6:continue
        slope=float(vy/vx)
        # Intersect the nearby measured component with the actual tilted shaft.
        tilt=(owner_axis[-1][0]-owner_axis[0][0])/(owner_axis[-1][1]-owner_axis[0][1])
        denominator=1-slope*tilt
        if abs(denominator)<1e-6:continue
        cut_y=float((py+slope*(x-px-tilt*y))/denominator)
        error=abs(cut_y-y)
        residual=float(np.percentile(abs(fy-(py+slope*(fx-px))),90))
        compatible=(abs(slope)<=.8 and abs(slope-expected)<=PARAMETERS['max_slope_difference']
                    and error<=radius and residual<=PARAMETERS['max_residual_p90_px'])
        fits.append(dict(horizontal_span_px=int(width),slope=slope,cut_y_px=cut_y,
                         intersection_error_px=error,residual_p90_px=residual,compatible=compatible))
    return dict(visible=True,reason='measured_near_view',visible_columns=int(visible.sum()),
                visible_fraction=float(visible.mean()),components=fits,
                continuation=any(fit['compatible'] for fit in fits),bbox=[xa,ya,xb,yb])


def filter_unsupported_extrapolations(rgb,well,contacts,wells,roi,exclude_boxes=(),rejected=None):
    actions=[]
    for contact in contacts:
        if not contact_is_selected(contact) or not contact.get('used_for_layers',True):continue
        if contact.get('support')!='one_sided' or contact.get('reference_line') or contact.get('color_rejected'):continue
        # Strong contour provenance is evaluated in its own detector. This
        # filter targets only unsupported extrapolations of local segments.
        if (contact.get('boundary_path_chain_id') or contact.get('trace') or
                contact.get('dashed_evidence') or contact.get('dotted_evidence')):continue
        gap=_source_gap(contact)
        if gap is None or gap<PARAMETERS['min_source_gap_px']:continue
        sides={side:_side_evidence(rgb,contact,side,well['axis'],wells,exclude_boxes,roi) for side in ['L','R']}
        should_reject=all(s['visible'] and not s['continuation'] for s in sides.values())
        evidence=dict(source_gap_px=gap,sides=sides,action='reject_unsupported_extrapolation' if should_reject else 'preserve')
        contact['continuation_evidence']=evidence
        if should_reject:
            contact['selected_for_layers']=False
            action=dict(point_px=list(contact['point_px']),reason='unsupported_near_shaft_extrapolation',evidence=evidence)
            actions.append(action)
            if rejected is not None:rejected.append(action)
    return actions
