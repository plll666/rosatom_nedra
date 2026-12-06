"""Whole-profile directional stroke chains, intersected with local well axes.

Promoted from the measured boundary_graph experiment. This is geometric
candidate extraction, not a geological interpretation or lithology classifier.
All bridges remain explicit; no workbook/reference enters extraction.
"""
from __future__ import annotations

import cv2
import numpy as np

from .boundary_paths import path_axis_intersection
from .contact_tracing import same_stroke
from .layers import contact_is_selected

# Fixed before evaluation: geometric values are original-image pixels.
PARAMS=dict(min_segment_span=12,max_abs_slope=.75,max_gap=50,
            max_occluded_gap=85,max_tangent_difference=.20,
            max_extrapolation_error=7,min_chain_span=220,min_observed_fraction=.65,
            min_largest_segment=35,near_duplicate_px=3)

def line_map(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    neutral=np.ptp(rgb.astype(np.int16),axis=2)<65
    response=np.zeros(gray.shape,np.float32)
    tangent=np.zeros(gray.shape,np.float32)
    for sigma in (.8,1.3,2.):
        sm=cv2.GaussianBlur(gray,(0,0),sigma)
        xx=cv2.Sobel(sm,cv2.CV_32F,2,0,ksize=3)*sigma*sigma
        yy=cv2.Sobel(sm,cv2.CV_32F,0,2,ksize=3)*sigma*sigma
        xy=cv2.Sobel(sm,cv2.CV_32F,1,1,ksize=3)*sigma*sigma
        delta=np.sqrt((xx-yy)**2+4*xy*xy)
        large=(xx+yy+delta)/2
        small=(xx+yy-delta)/2
        ridge=np.maximum(large,0)*np.exp(-2*(small/(np.abs(large)+1e-6))**2)
        # Eigenvector of positive largest curvature is normal to dark line.
        theta=.5*np.arctan2(2*xy,xx-yy)+np.pi/2
        choose=ridge>response
        tangent[choose]=theta[choose];response[choose]=ridge[choose]
    response*=neutral
    high=float(np.percentile(response[response>0],95)) if np.any(response>0) else 1.
    return gray,neutral,np.clip(response/max(high,1e-6),0,1),tangent

def find_profile_chains(rgb,roi,wells,diagnostics):
    x0,y0,x1,y1=map(int,roi)
    patch=rgb[y0:y1,x0:x1]
    gray,neutral,ridge,tangent=line_map(patch)
    h,w=gray.shape
    hidden=np.zeros((h,w),np.uint8)
    for d in diagnostics['candidates']:
        if not d.get('accepted') or not d.get('refined_axis'):continue
        for record in d.get('headers',[])+d.get('footers',[])+d.get('water_records',[]):
            a,b,c,e=record['bbox'];a=max(0,int(a-x0)-2);b=max(0,int(b-y0)-2)
            c=min(w,int(c-x0)+3);e=min(h,int(e-y0)+3)
            if a<c and b<e:hidden[b:e,a:c]=1
    for well in wells:
        a,b=well['axis'][0],well['axis'][-1]
        cv2.line(hidden,(round(a[0]-x0),round(a[1]-y0)),
                 (round(b[0]-x0),round(b[1]-y0)),1,12)
    hidden|=(~neutral).astype(np.uint8)
    clean=(gray*255).astype(np.uint8);clean[hidden>0]=255
    raw=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(clean)[0]
    segments=[]
    reference_lines=[r for d in diagnostics['candidates'] if d.get('kind')=='calibration'
                     for r in d.get('reference_lines',[])]
    for a,b,c,d in ([] if raw is None else raw[:,0]):
        if a>c:a,b,c,d=c,d,a,b
        dx=float(c-a)
        if dx<PARAMS['min_segment_span']:continue
        slope=float((d-b)/dx)
        if abs(slope)>PARAMS['max_abs_slope']:continue
        if abs(slope)<.015 and any(abs((b+d)/2+y0-r['y_px'])<4 for r in reference_lines):continue
        # A long geometric seed must also follow local dark-line orientation.
        xs=np.linspace(a,c,max(4,int(dx/3)))
        ys=b+slope*(xs-a)
        ix=np.clip(np.rint(xs).astype(int),0,w-1);iy=np.clip(np.rint(ys).astype(int),0,h-1)
        alignment=np.abs(np.cos(tangent[iy,ix]-np.arctan(slope)))
        orient=float(np.mean(alignment))
        if orient<.65:continue
        segments.append(dict(a=float(a),b=float(b),c=float(c),d=float(d),slope=slope,
                             span=dx,orientation=orient,ridge=float(ridge[iy,ix].mean())))
    segments.sort(key=lambda s:(s['c'],s['a']))
    arr=np.asarray([[s[k] for k in ('a','b','c','d','slope','span')] for s in segments])
    if not len(arr):return [],dict(segment_count=0,chains=[])
    score=arr[:,5].copy();parent=np.full(len(arr),-1,int)
    links=0
    for j,s in enumerate(segments):
        if j==0:continue
        previous=arr[:j]
        gap=s['a']-previous[:,2]
        ds=abs(s['slope']-previous[:,4])
        pred=previous[:,3]+previous[:,4]*gap
        back=s['b']-s['slope']*gap
        mismatch=np.maximum(abs(pred-s['b']),abs(back-previous[:,3]))
        valid=(gap>=-2)&(gap<=PARAMS['max_occluded_gap'])&(ds<=PARAMS['max_tangent_difference'])&(mismatch<=PARAMS['max_extrapolation_error'])
        candidates=np.flatnonzero(valid)
        best=None
        for i in candidates:
            g=max(0.,float(gap[i]));p=segments[i]
            if g>0:
                xs=np.arange(int(np.ceil(p['c'])),int(np.floor(s['a']))+1)
                if len(xs):
                    ys=np.interp(xs,[p['c'],s['a']],[p['d'],s['b']])
                    ix=np.clip(xs,0,w-1);iy=np.clip(np.rint(ys).astype(int),0,h-1)
                    occult=float(hidden[iy,ix].mean())
                else:occult=0.
            else:occult=0.
            if g>PARAMS['max_gap'] and occult<.6:continue
            cost=.65*g+35*float(ds[i])+1.5*float(mismatch[i])
            value=score[i]+s['span']-cost
            links+=1
            if value>score[j] and (best is None or value>best[0]):best=(value,i)
        if best is not None:score[j],parent[j]=best
    chains=[];seen=set()
    for end in np.argsort(score)[::-1]:
        ids=[];cur=int(end)
        while cur>=0:ids.append(cur);cur=int(parent[cur])
        ids=ids[::-1]
        if len(ids)<2:continue
        group=[segments[i] for i in ids]
        start=group[0]['a'];finish=group[-1]['c'];span=finish-start
        if span<PARAMS['min_chain_span'] or max(s['span'] for s in group)<PARAMS['min_largest_segment']:continue
        if sum(i in seen for i in ids)/len(ids)>.6:continue
        xs=np.arange(int(np.ceil(start)),int(np.floor(finish))+1)
        path_y=np.full(len(xs),np.nan);observed=np.zeros(len(xs),bool)
        for s in group:
            keep=(xs>=s['a'])&(xs<=s['c'])
            path_y[keep]=s['b']+s['slope']*(xs[keep]-s['a']);observed[keep]=True
        known=np.isfinite(path_y)
        if not known.any():continue
        path_y=np.interp(xs,xs[known],path_y[known])
        fraction=float(observed.mean())
        if fraction<PARAMS['min_observed_fraction']:continue
        # Long consistent chains, not unrestricted dark-pixel paths, provide
        # evidence. Direction affects both seed acceptance and graph edges.
        chain=dict(id=f'chain-{len(chains)+1}',span_px=float(span),
                   observed_fraction=fraction,segment_count=len(ids),score=float(score[end]),
                   path_px=np.column_stack([xs+x0,path_y+y0]).tolist(),
                   observed_x_ranges=[[s['a']+x0,s['c']+x0] for s in group],
                   segments=[dict(s,a=s['a']+x0,b=s['b']+y0,c=s['c']+x0,d=s['d']+y0) for s in group])
        # Near-identical LSD edges must not appear as two geology contacts.
        duplicate=False
        for old in chains:
            op=np.asarray(old['path_px']);lo=max(xs[0]+x0,op[0,0]);hi=min(xs[-1]+x0,op[-1,0])
            if hi-lo<.6*min(span,old['span_px']):continue
            sample=np.arange(lo,hi+1,4)
            distance=np.abs(np.interp(sample,xs+x0,path_y+y0)-np.interp(sample,op[:,0],op[:,1]))
            if np.median(distance)<3 and np.percentile(distance,90)<5:duplicate=True;break
        if duplicate:continue
        chains.append(chain);seen.update(ids)
    return chains,dict(segment_count=len(segments),graph_links=links,chain_count=len(chains))

def intersect_profile_chains(well,chains):
    axis=well['axis'];contacts=[]
    for chain in chains:
        point=path_axis_intersection(chain['path_px'],axis)
        if point is None or not axis[0][1]+8<point[1]<axis[-1][1]-8:continue
        # Require actual stroke support near BOTH sides of shaft; the shaft
        # itself is an explicitly masked interruption, not a measured contact.
        x=point[0];ranges=chain['observed_x_ranges']
        left=sum(max(0,min(b,x-8)-max(a,x-100)) for a,b in ranges)
        right=sum(max(0,min(b,x+100)-max(a,x+8)) for a,b in ranges)
        if min(left,right)<15:continue
        nearby=[s for s in chain['segments'] if s['a']<x+160 and s['c']>x-160]
        evidence=[dict(segment=[[s['a'],s['b']],[s['c'],s['d']]],
                       length_px=float(np.hypot(s['c']-s['a'],s['d']-s['b'])),
                       slope=s['slope'],side='L' if (s['a']+s['c'])/2<x else 'R') for s in nearby]
        contacts.append(dict(point_px=point,selected_for_layers=True,requires_review=True,
            support='bilateral',method='directional_stroke_graph',chain_id=chain['id'],
            segments=evidence,observed_fraction=chain['observed_fraction']))
    kept=[]
    for c in sorted(contacts,key=lambda c:-c['observed_fraction']):
        if not any(abs(c['point_px'][1]-q['point_px'][1])<3 for q in kept):kept.append(c)
    return sorted(kept,key=lambda c:c['point_px'][1])


def merge_profile_contacts(rgb, local_contacts, profile_contacts, rejected=None):
    """Preserve local evidence and suppress graph duplicates on the same stroke.

    A near point alone is sufficient only inside raster quantization (3 px).
    Wider merging requires compatible slopes AND separate off-shaft ink checks.
    """
    output=list(local_contacts)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    for candidate in profile_contacts:
        duplicate=next((c for c in output if contact_is_selected(c) and
            (abs(c['point_px'][1]-candidate['point_px'][1])<=3 or same_stroke(c,candidate,gray))),None)
        if duplicate is not None:
            # A suppressed point is still independent provenance for the kept
            # contact. Do not discard the measured contour needed downstream.
            ids = duplicate.setdefault('supporting_chain_ids', [])
            for key in [duplicate.get('chain_id'), candidate.get('chain_id')]:
                if key is not None and key not in ids:
                    ids.append(key)
            if rejected is not None:
                rejected.append(dict(reason='duplicate_profile_stroke',detector='directional_stroke_graph',
                                     point_px=candidate['point_px'],kept_point_px=duplicate['point_px'],
                                     chain_id=candidate['chain_id']))
            continue
        output.append(candidate)
    return sorted(output,key=lambda c:c['point_px'][1])
