"""Suppress redundant one-sided detections using shared, observed source strokes.

Close intersection coordinates are only a search bound. All candidate source
segments must be covered by the stronger contact's raster stroke evidence.
"""
from __future__ import annotations

from copy import deepcopy
import cv2
import numpy as np

from .contact_tracing import MERGE_MAX_DISTANCE_PX,MERGE_MAX_SLOPE_DIFF
from .layers import boundary_y,contact_is_selected

PARAMETERS = dict(max_axis_distance_px=MERGE_MAX_DISTANCE_PX,
                  max_segment_slope_difference=MERGE_MAX_SLOPE_DIFF,
                  model_to_ink_tolerance_px=2.5, min_shared_columns=60,
                  min_candidate_coverage=.65,max_distinct_run_fraction=.1,
                  min_segment_span_px=30,shaft_margin_px=24)


def _segments(contact):
    seen=set();output=[]
    for source in contact.get('segments',[])+contact.get('supporting_segments',[]):
        ends=source.get('segment')
        if not ends:continue
        a,b=sorted(np.asarray(ends,float).tolist())
        if b[0]-a[0]<PARAMETERS['min_segment_span_px']:continue
        key=tuple(a+b)
        if key in seen:continue
        seen.add(key);output.append((a,b))
    return output


def _runs(mask,offset):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return [(int(a+offset),int(b-1+offset)) for a,b in zip(edges[::2],edges[1::2])]


def _membership(runs,y):
    tolerance=PARAMETERS['model_to_ink_tolerance_px']
    return {i for i,(a,b) in enumerate(runs) if a-tolerance<=y<=b+tolerance}


def _column_relation(rgb,x,ya,yb,wells,boxes):
    if not 0<=x<rgb.shape[1] or abs(ya-yb)>MERGE_MAX_DISTANCE_PX:return None
    low=max(0,int(np.floor(min(ya,yb)-3)));high=min(rgb.shape[0],int(np.ceil(max(ya,yb)+3))+1)
    if high-low<3:return None
    for well in wells:
        a,b=np.asarray(well['axis'],float)[[0,-1]]
        if b[1]<=a[1]:continue
        mid=(ya+yb)/2;wx=a[0]+(mid-a[1])*(b[0]-a[0])/(b[1]-a[1])
        if a[1]<=mid<=b[1] and abs(x-wx)<PARAMETERS['shaft_margin_px']:return None
    for a,b,c,d in boxes:
        if a-2<=x<c+2 and not(high<b-2 or low>=d+2):return None
    pixels=rgb[low:high,x].astype(np.int16)
    chroma=np.ptp(pixels,axis=1);brightness=pixels.mean(axis=1)
    if np.any((chroma>40)&(brightness<245)):return None
    runs=_runs((brightness<200)&(chroma<=40),low)
    ra,rb=_membership(runs,ya),_membership(runs,yb)
    distinct=any(i!=j for i in ra for j in rb)
    same=bool(ra&rb) and not distinct
    # If two distinct runs independently support the two models, close layers
    # are possible; do not turn them into one contact.
    return dict(same=same,distinct=distinct)


def _has_two_near_strokes(rgb,first,second,wells,boxes):
    x=(first['point_px'][0]+second['point_px'][0])/2
    for lo,hi in [(-100,-30),(30,100)]:
        xs=np.arange(round(x+lo),round(x+hi),2)
        a=boundary_y(first,xs.astype(float),first['point_px'])
        b=boundary_y(second,xs.astype(float),second['point_px'])
        distinct=0;usable=0
        for ix,ya,yb in zip(xs,a,b):
            relation=_column_relation(rgb,int(ix),float(ya),float(yb),wells,boxes)
            if relation is None:continue
            usable+=1;distinct+=relation['distinct']
        if usable>=15 and distinct>=8:return True
    return False


def covered_source_evidence(rgb,candidate,keeper,wells,exclude_boxes=()):
    sources,owners=_segments(candidate),_segments(keeper)
    if not sources or not owners:return dict(covered=False,reason='missing_observed_segments')
    if _has_two_near_strokes(rgb,candidate,keeper,wells,exclude_boxes):
        return dict(covered=False,reason='distinct_near_strokes')
    summaries=[]
    for a,b in sources:
        xs=np.arange(int(np.ceil(a[0])),int(np.floor(b[0]))+1)
        slope=(b[1]-a[1])/(b[0]-a[0]);ys=a[1]+slope*(xs-a[0])
        matched=np.zeros(len(xs),bool);distinct=np.zeros(len(xs),bool)
        for u,v in owners:
            other_slope=(v[1]-u[1])/(v[0]-u[0])
            if abs(other_slope-slope)>PARAMETERS['max_segment_slope_difference']:continue
            indices=np.flatnonzero((xs>=u[0])&(xs<=v[0]))
            for index in indices:
                py=u[1]+other_slope*(xs[index]-u[0])
                relation=_column_relation(rgb,int(xs[index]),float(ys[index]),float(py),wells,exclude_boxes)
                if relation is None:continue
                matched[index]|=relation['same'];distinct[index]|=relation['distinct']
        count=int(matched.sum());fraction=float(matched.mean());conflict=float(distinct.mean())
        accepted=(count>=PARAMETERS['min_shared_columns'] and fraction>=PARAMETERS['min_candidate_coverage']
                  and conflict<=PARAMETERS['max_distinct_run_fraction'])
        summaries.append(dict(segment=[a,b],shared_columns=count,source_columns=len(xs),
                              coverage=fraction,distinct_run_fraction=conflict,covered=accepted))
    return dict(covered=all(s['covered'] for s in summaries),reason='shared_observed_stroke',segments=summaries)


def suppress_redundant_contacts(rgb,contacts,wells,exclude_boxes=(),rejected=None):
    # Freeze comparison evidence: a just-suppressed child may never provide
    # supporting segments for a later merge through a chain of close contacts.
    keepers=[(contact,deepcopy(contact)) for contact in contacts
             if contact_is_selected(contact) and contact.get('used_for_layers',True)
             and contact.get('support')=='bilateral' and not contact.get('reference_line')]
    actions=[]
    for candidate in contacts:
        if (not contact_is_selected(candidate) or not candidate.get('used_for_layers',True)
                or candidate.get('support')!='one_sided' or candidate.get('reference_line')
                or candidate.get('dash_recovery_evidence')):continue
        choices=[]
        for owner,snapshot in keepers:
            delta=abs(candidate['point_px'][1]-snapshot['point_px'][1])
            if delta>PARAMETERS['max_axis_distance_px']:continue
            evidence=covered_source_evidence(rgb,candidate,snapshot,wells,exclude_boxes)
            if evidence['covered']:choices.append((delta,owner,evidence))
        if not choices:continue
        _,owner,evidence=min(choices,key=lambda item:item[0])
        candidate['selected_for_layers']=False
        candidate['duplicate_of_point_px']=list(owner['point_px'])
        ids=owner.setdefault('supporting_chain_ids',[])
        for key in [candidate.get('chain_id'),*candidate.get('supporting_chain_ids',[])]:
            if key is not None and key not in ids:ids.append(key)
        action=dict(reason='redundant_observed_stroke',point_px=list(candidate['point_px']),
                    kept_point_px=list(owner['point_px']),evidence=evidence)
        actions.append(action)
        if rejected is not None:rejected.append(action)
    return actions
