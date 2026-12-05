"""Dense dotted stroke chains for the additional profile_dotted mode.

Not a geological classifier. Source pixels remain immutable. Paths are linear
interpolations between observed component centers; gaps are explicit evidence.
"""
from __future__ import annotations
import cv2
import numpy as np

PARAMS=dict(gray_threshold=230,neutral_chroma=25,min_area=3,max_area=100,
    max_width=18,max_height=14,max_aspect=3.,max_link_dx=45.,max_abs_slope=.8,
    tangent_tolerance=.24,max_prediction_error=2.,max_background_ratio=1.8,min_span=220.,min_count=22,max_median_pitch=18.,
    max_pitch_p90_ratio=3.,min_side_count=6,side_window=150.,max_axis_gap=65.)


def _find_components(rgb,roi,axes=(),exclude_boxes=()):
    x0,y0,x1,y1=map(int,roi)
    patch=rgb[y0:y1,x0:x1]
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    mask=((gray<PARAMS['gray_threshold']) &
          (np.ptp(patch.astype(np.int16),axis=2)<=PARAMS['neutral_chroma'])).astype(np.uint8)
    for axis in axes:
        a,b=np.asarray(axis)[[0,-1]]
        cv2.line(mask,(round(a[0]-x0),round(a[1]-y0)),
                 (round(b[0]-x0),round(b[1]-y0)),0,14)
    for a,b,c,d in exclude_boxes:
        xa,xb=max(0,int(a-x0)-2),min(mask.shape[1],int(c-x0)+3)
        ya,yb=max(0,int(b-y0)-2),min(mask.shape[0],int(d-y0)+3)
        if xa<xb and ya<yb: mask[ya:yb,xa:xb]=0
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    output=[]
    for (x,y,w,h,area),(cx,cy) in zip(stats[1:],centers[1:]):
        if not PARAMS['min_area']<=area<=PARAMS['max_area']:continue
        if not 2<=w<=PARAMS['max_width'] or not 2<=h<=PARAMS['max_height']:continue
        if max(w/h,h/w)>PARAMS['max_aspect']:continue
        # Thin isolated symbols have low filled area; compact ink is required.
        if area/(w*h)<.45:continue
        output.append(dict(point=[float(cx+x0),float(cy+y0)],
            bbox=[int(x+x0),int(y+y0),int(x+x0+w),int(y+y0+h)],area=int(area)))
    return sorted(output,key=lambda c:c['point'][0])


def _build_chains(items):
    if not items:return []
    p=np.asarray([c['point'] for c in items]);n=len(p)
    score=np.ones(n);parent=np.full(n,-1,int);last_slope=np.full(n,np.nan)
    counts=np.ones(n,int)
    # Directed chain with slope-memory: sparse marks cannot contribute an LSD
    # tangent. Penalize turning and missing marks rather than using a dark path.
    for j in range(n):
        lo=np.searchsorted(p[:,0],p[j,0]-PARAMS['max_link_dx'])
        candidates=np.arange(lo,j)
        if not len(candidates):continue
        dx=p[j,0]-p[candidates,0];dy=p[j,1]-p[candidates,1]
        valid=(dx>=3)&(np.abs(dy)<=PARAMS['max_abs_slope']*dx)
        candidates=candidates[valid];dx=dx[valid];dy=dy[valid]
        if not len(candidates):continue
        slopes=dy/dx
        turn=np.abs(slopes-last_slope[candidates]);turn[np.isnan(turn)]=0
        prediction_error=np.abs(dy-last_slope[candidates]*dx)
        prediction_error[np.isnan(prediction_error)]=0
        valid=(turn<=PARAMS['tangent_tolerance']+1./dx)&(prediction_error<=PARAMS['max_prediction_error']+.001*dx**2)
        candidates=candidates[valid];dx=dx[valid];slopes=slopes[valid];turn=turn[valid]
        if not len(candidates):continue
        value=score[candidates]+1.-.018*np.maximum(0,dx-12)-.8*turn
        best=int(np.argmax(value));i=int(candidates[best])
        if value[best]>score[j]:
            score[j]=value[best];parent[j]=i;last_slope[j]=slopes[best];counts[j]=counts[i]+1
    output=[];used=set()
    for end in np.argsort(score)[::-1]:
        if counts[end]<PARAMS['min_count']:continue
        ids=[];cur=int(end)
        while cur>=0:ids.append(cur);cur=int(parent[cur])
        ids=ids[::-1];pts=p[ids];span=pts[-1,0]-pts[0,0]
        if span<PARAMS['min_span']:continue
        if sum(i in used for i in ids)>.5*len(ids):continue
        gaps=np.diff(pts[:,0]);pitch=float(np.median(gaps))
        if pitch>PARAMS['max_median_pitch'] or np.percentile(gaps,90)>PARAMS['max_pitch_p90_ratio']*pitch:continue
        widths=np.asarray([items[i]['bbox'][2]-items[i]['bbox'][0] for i in ids])
        if not 1.5<=pitch/np.median(widths)<=8:continue
        # A row inside a dense 2-D dot field is ambiguous with hatch texture.
        # Count comparable compact marks in neighbouring strips; preserve an
        # isolated close pair, but do not emit rows of a whole repeated field.
        nearby=p[(p[:,0]>=pts[0,0])&(p[:,0]<=pts[-1,0])]
        distance=np.abs(nearby[:,1]-np.interp(nearby[:,0],pts[:,0],pts[:,1]))
        background_ratio=float(np.count_nonzero((distance>3)&(distance<=40))/len(ids))
        if background_ratio>=PARAMS['max_background_ratio']:continue
        chain=dict(id=f'dotted-{len(output)+1}',points_px=pts.tolist(),background_ratio=background_ratio,
            component_ids=ids,components=[items[i] for i in ids],
            span_px=float(span),count=len(ids),median_pitch_px=pitch,
            max_gap_px=float(gaps.max()),score=float(score[end]))
        output.append(chain);used.update(ids)
    return output


def intersect_dotted_chains(axis,chains):
    from section_engine.boundary_paths import path_axis_intersection
    result=[]
    for chain in chains:
        point=path_axis_intersection(chain['points_px'],axis)
        if point is None or not axis[0][1]+12<point[1]<axis[-1][1]-12:continue
        pts=np.asarray(chain['points_px']);x,y=point
        left=pts[(pts[:,0]<x-8)&(pts[:,0]>=x-PARAMS['side_window'])]
        right=pts[(pts[:,0]>x+8)&(pts[:,0]<=x+PARAMS['side_window'])]
        if min(len(left),len(right))<PARAMS['min_side_count']:continue
        if right[0,0]-left[-1,0]>PARAMS['max_axis_gap']:continue
        # Measure from observed centers around the interruption, not expected y.
        segments=[]
        for side,points in [('L',left),('R',right)]:
            slope,intercept=np.polyfit(points[:,0]-x,points[:,1],1)
            residual=np.abs(points[:,1]-(slope*(points[:,0]-x)+intercept))
            if np.percentile(residual,90)>3.:break
            segments.append(dict(side=side,segment=[points[0].tolist(),points[-1].tolist()],
                slope=float(slope),length_px=float(np.linalg.norm(points[-1]-points[0])),
                residual_p90_px=float(np.percentile(residual,90))))
        if len(segments)!=2:continue
        result.append(dict(point_px=point,selected_for_layers=True,requires_review=True,
            support='bilateral',method='dense_dotted_components',chain_id=chain['id'],
            segments=segments,dotted_evidence=dict(component_count=chain['count'],
            left_count=len(left),right_count=len(right),median_pitch_px=chain['median_pitch_px'],
            axis_gap_px=float(right[0,0]-left[-1,0]),observed_centers_px=pts.tolist())))
    return sorted(result,key=lambda c:c['point_px'][1])


def find_dotted_chains(rgb,roi,wells,diagnostics):
    boxes=[]
    for d in diagnostics['candidates']:
        if not d.get('accepted'):continue
        boxes.extend(r['bbox'] for r in d.get('headers',[])+d.get('footers',[])+d.get('water_records',[]))
    items=_find_components(rgb,roi,[w['axis'] for w in wells],boxes)
    chains=_build_chains(items)
    return chains,dict(component_count=len(items),chain_count=len(chains))
