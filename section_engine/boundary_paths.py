"""Bounded minimum-cost paths through faint neutral strokes, without training.

Control points are image coordinates, supplied by a person or measured segments.
The output separates observed ink from bridges: a cheap path alone is no proof
that a geological boundary exists.
"""
from __future__ import annotations

import cv2
import numpy as np


def trace_boundary(rgb, control_points, *, corridor_px=18, max_gap_px=35):
    if len(control_points)<2 or corridor_px<2 or max_gap_px<0:
        raise ValueError('At least two control points and a positive corridor are required')
    points=np.asarray(control_points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():
        raise ValueError('Invalid control point coordinates')
    h,w=rgb.shape[:2]
    if np.any(points<0) or np.any(points[:,0]>=w) or np.any(points[:,1]>=h):
        raise ValueError('Control points are outside the image')
    if points[-1,0]<points[0,0]:
        points=points[::-1]
    if np.any(np.diff(points[:,0])<=0):
        raise ValueError('Control points must be strictly monotonic in x')
    xs=np.arange(int(np.ceil(points[0,0])),int(np.floor(points[-1,0]))+1)
    if len(xs)<3:
        raise ValueError('Trace needs at least three image columns')
    reference=np.interp(xs,points[:,0],points[:,1])
    y0=max(0,int(np.floor(reference.min()-corridor_px-4)))
    y1=min(h,int(np.ceil(reference.max()+corridor_px+5)))
    patch=rgb[y0:y1,xs[0]:xs[-1]+1]
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    neutral=np.ptp(patch.astype(np.int16),axis=2)<65
    # Contrast normalization retains faint gray strokes. Colored curves are
    # missing evidence, even if a path can bridge across their locations.
    response=np.clip((255-gray.astype(float))/55,0,1)*neutral
    observed=(gray<240)&neutral
    observed=cv2.dilate(observed.astype(np.uint8),np.ones((3,1),np.uint8)).astype(bool)
    offsets=np.arange(-corridor_px,corridor_px+1)
    centers=np.round(reference).astype(int)
    ys=centers[:,None]+offsets[None,:]
    valid=(ys>=0)&(ys<h)
    local_y=np.clip(ys-y0,0,patch.shape[0]-1)
    cost=1-response[local_y,np.arange(len(xs))[:,None]]
    cost+=.035*(offsets[None,:]/corridor_px)**2
    cost[~valid]=np.inf
    # Anchor measured control points locally. Intermediate columns can move
    # within the corridor while a mild step penalty discourages zigzags.
    for x,y in points:
        i=int(np.argmin(abs(xs-x)))
        cost[i,abs(ys[i]-y)>2.5]=np.inf
    n=len(offsets);parents=np.full((len(xs),n),-1,np.int16)
    previous=cost[0].copy()
    for i in range(1,len(xs)):
        candidates=np.full((5,n),np.inf)
        for k,step in enumerate(range(-2,3)):
            indices=np.arange(n)+step
            good=(indices>=0)&(indices<n)
            candidates[k,good]=previous[indices[good]]+.09*abs(step)
        best=candidates.argmin(axis=0)
        parents[i]=np.arange(n)+best-2
        previous=cost[i]+candidates[best,np.arange(n)]
    j=int(previous.argmin())
    if not np.isfinite(previous[j]):
        return {'status':'rejected','reason':'no_path_in_corridor','path_px':[],
            'observed_fraction':0.,'longest_bridge_px':len(xs)}
    chosen=np.empty(len(xs),int)
    for i in range(len(xs)-1,-1,-1):
        chosen[i]=j
        if i:j=int(parents[i,j])
    path_y=ys[np.arange(len(xs)),chosen]
    support=observed[path_y-y0,np.arange(len(xs))]
    runs=[];begin=None
    for i,flag in enumerate([*support,True]):
        if not flag and begin is None:begin=i
        if flag and begin is not None:
            runs.append([begin,i]);begin=None
    longest=max((b-a for a,b in runs),default=0)
    fraction=float(support.mean())
    accepted=fraction>=.75 and longest<=max_gap_px
    return {'status':'candidate' if accepted else 'rejected',
        'reason':None if accepted else 'insufficient_observed_stroke',
        'path_px':np.column_stack([xs,path_y]).astype(float).tolist(),
        'observed_fraction':fraction,'longest_bridge_px':longest,
        'bridges_x_px':[[int(xs[a]),int(xs[min(b,len(xs)-1)])] for a,b in runs],
        'method':'bounded_minimum_cost_path','requires_review':True}


def path_axis_intersection(path_px, axis):
    if not path_px:
        return None
    points=np.asarray(path_px,float)
    (xt,yt),(xb,yb)=axis[0],axis[-1]
    if yb<=yt:return None
    side=points[:,0]-(xt+(xb-xt)*(points[:,1]-yt)/(yb-yt))
    crossings=[]
    for i in range(len(points)-1):
        if side[i]==0:crossings.append(points[i])
        elif side[i]*side[i+1]<0:
            t=side[i]/(side[i]-side[i+1]);crossings.append(points[i]+t*(points[i+1]-points[i]))
    if side[-1]==0:crossings.append(points[-1])
    return crossings[0].tolist() if len(crossings)==1 else None


def find_contacts_traced(rgb, axis, roi, exclude_boxes=(), rejected=None):
    """Add well-supported paths between short neutral segments on both sides.

    Existing hybrid contacts are preserved. A trace may add a contact only with
    substantial observed support; unsupported bridges remain rejection records.
    This is conservative and cannot recover boundaries absent from the raster.
    """
    from .contact_tracing import find_contacts_hybrid
    from .layers import contact_is_selected
    contacts=find_contacts_hybrid(rgb,axis,roi,exclude_boxes,rejected=rejected)
    log=rejected.append if rejected is not None else lambda item:None
    (xt,yt),(xb,yb)=axis[0],axis[-1]
    if yb<=yt:return contacts
    xmid=(xt+xb)/2
    x0,x1=max(roi[0],int(xmid-380)),min(roi[2],int(xmid+380))
    y0,y1=max(roi[1],int(yt+12)),min(roi[3],int(yb-12))
    if y1-y0<30 or x1-x0<200:return contacts
    patch=rgb[y0:y1,x0:x1].copy()
    for box in exclude_boxes:
        a,b,c,d=box;xa,xb0=max(0,int(a-x0)-3),min(patch.shape[1],int(c-x0)+4)
        ya,yb0=max(0,int(b-y0)-3),min(patch.shape[0],int(d-y0)+4)
        if xa<xb0 and ya<yb0:patch[ya:yb0,xa:xb0]=255
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    gray[np.ptp(patch.astype(np.int16),axis=2)>65]=255
    pools={'L':[],'R':[]}
    for side,a,b in [('L',x0,int(xmid-20)),('R',int(xmid+30),x1)]:
        if b-a<30:continue
        lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray[:,a-x0:b-x0])[0]
        if lines is None:continue
        for xx,yy,xx2,yy2 in lines[:,0]:
            first=[float(xx+a),float(yy+y0)];second=[float(xx2+a),float(yy2+y0)]
            left,right=sorted([first,second]);dx=right[0]-left[0]
            if dx<25:continue
            slope=(right[1]-left[1])/dx
            if abs(slope)>.6:continue
            cut=left[1]+slope*(xmid-left[0])
            if not yt+12<cut<yb-12:continue
            pools[side].append({'segment':[left,right],'slope':slope,'side':side,
                'length_px':float(np.hypot(dx,right[1]-left[1])),'cut':cut})
    hypotheses=[];seen=set()
    selected=[c for c in contacts if contact_is_selected(c)]
    for left in pools['L']:
        close=[right for right in pools['R'] if abs(left['cut']-right['cut'])<=12
            and abs(left['slope']-right['slope'])<=.15]
        for right in sorted(close,key=lambda r:abs(r['cut']-left['cut']))[:2]:
            cut=(left['cut']+right['cut'])/2
            if any(abs(c['point_px'][1]-cut)<5 for c in selected):continue
            key=(round(cut/4),round((left['slope']+right['slope'])/.2))
            if key in seen:continue
            seen.add(key)
            start,end=left['segment'][0],right['segment'][-1]
            if end[0]-start[0]<180 or max(left['length_px'],right['length_px'])<55:continue
            hypotheses.append((min(left['length_px'],right['length_px']),left,right))
    for _,left,right in sorted(hypotheses,key=lambda h:-h[0])[:70]:
        controls=[left['segment'][0],left['segment'][1],right['segment'][0],right['segment'][1]]
        controls=np.asarray([[x-x0,y-y0] for x,y in controls],float)
        ph,pw=patch.shape[:2]
        if np.any(controls< -2) or np.any(controls[:,0]>pw+1) or np.any(controls[:,1]>ph+1):
            log({'reason':'trace_control_outside_patch','detector':'bounded_path','control_points':controls.tolist()})
            continue
        # LSD endpoints are subpixel estimates and may overshoot a raster
        # edge by a fraction of a pixel. Clamp only those bounded estimates;
        # the public trace_boundary input validation remains strict.
        controls[:,0]=np.clip(controls[:,0],0,pw-1)
        controls[:,1]=np.clip(controls[:,1],0,ph-1)
        if np.any(np.diff(controls[:,0])<=0):
            log({'reason':'nonmonotonic_generated_trace','detector':'bounded_path'})
            continue
        path=trace_boundary(patch,controls,corridor_px=14,max_gap_px=35)
        global_path=[[x+x0,y+y0] for x,y in path['path_px']]
        point=path_axis_intersection(global_path,axis)
        if path['status']!='candidate' or path['observed_fraction']<.85 or point is None:
            log({'reason':'unsupported_trace','detector':'bounded_path',
                'point_px':point,'observed_fraction':path['observed_fraction'],
                'longest_bridge_px':path['longest_bridge_px']})
            continue
        if not yt+12<point[1]<yb-12 or any(abs(c['point_px'][1]-point[1])<5 for c in selected):continue
        candidate={'point_px':point,'support':'bilateral','side_disagreement_px':abs(left['cut']-right['cut']),
            'segments':[left,right],'method':'short_segments_bounded_path','detectors':['lsd','bounded_path'],
            'selected_for_layers':True,'requires_review':True,
            'trace':{**path,'path_px':global_path,
                'bridges_x_px':[[a+x0,b+x0] for a,b in path.get('bridges_x_px',[])]}}
        contacts.append(candidate);selected.append(candidate)
    return sorted(contacts,key=lambda c:c['point_px'][1])
