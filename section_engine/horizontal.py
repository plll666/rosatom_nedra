"""Metric scale from a labelled raster ruler, never from scan DPI or 1:N alone."""
import re
import cv2
import numpy as np


def propose_ruler_windows(rgb,panel_bbox=None):
    """Find a short ruler with regular, finite ticks before expensive OCR.

    Long uninterrupted table columns are not ruler ticks. Recognition is then
    limited to a few narrow strips rather than an entire dense title/table area.
    """
    h,w=rgb.shape[:2]
    px0,py0,px1,py1=panel_bbox if panel_bbox is not None else [0,0,w,h]
    if not 0<=px0<px1<=w or not 0<=py0<py1<=h:raise ValueError('Invalid ruler panel bounds')
    pw,ph=px1-px0,py1-py0
    x0=int(px0+pw*.6);y0=int(py0+ph*.6)
    patch=rgb[y0:py1,x0:px1]
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    ink=((gray<180)&(np.ptp(patch.astype(np.int16),axis=2)<65)).astype(np.uint8)
    minimum=max(70,round(pw*.02))
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,minimum),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(horizontal)
    half=max(40,min(120,round(pw*.01)));windows=[]
    for x,y,cw,ch,area in stats[1:]:
        if cw<minimum*1.7 or cw>pw*.5 or ch>12:continue
        cy=int(y+ch//2)
        a,b=max(0,cy-half),min(ink.shape[0],cy+half+1)
        strip=ink[a:b,x:x+cw];center=cy-a
        upward=np.cumprod(strip[:center+1][::-1],axis=0).sum(axis=0)
        downward=np.cumprod(strip[center:],axis=0).sum(axis=0)
        runs=upward+downward-1
        good=(runs>=10)&(runs<.7*(b-a))
        groups=[]
        for column in np.flatnonzero(good):
            if not groups or column-groups[-1][-1]>2:groups.append([int(column)])
            else:groups[-1].append(int(column))
        ticks=[float(np.mean(g)) for g in groups if len(g)<=max(8,round(pw*.002))]
        if len(ticks)<4:continue
        gaps=np.diff(ticks)
        if gaps.mean()<15 or gaps.std()/gaps.mean()>.18:continue
        box=[max(px0,int(x0+x+ticks[0]-60)),max(py0,y0+cy-90),
            min(px1,int(x0+x+ticks[-1]+75)),min(py1,y0+cy+40)]
        if any(abs((box[1]+box[3])-(old['bbox'][1]+old['bbox'][3]))<20
            and abs(box[0]-old['bbox'][0])<40 for old in windows):continue
        windows.append({'bbox':box,'tick_count':len(ticks),'tick_gap_cv':float(gaps.std()/gaps.mean()),
            'method':'short_regular_ticks_on_horizontal_stroke'})
    return sorted(windows,key=lambda d:(d['tick_gap_cv'],-d['tick_count']))[:4]


def infer_horizontal_scale(rgb,records):
    labels=[]
    for record in records:
        match=re.fullmatch(r'\s*(\d+(?:[.,]\d+)?)\s*([мm]?)\s*',record['text'],re.IGNORECASE)
        if not match:continue
        box=record['bbox']
        labels.append({'value_m':float(match[1].replace(',','.')),'has_unit':bool(match[2]),
            'x':(box[0]+box[2])/2,'y':(box[1]+box[3])/2,'record':record})
    groups=[]
    for label in sorted(labels,key=lambda l:l['y']):
        target=next((g for g in groups if abs(label['y']-np.median([a['y'] for a in g]))<16),None)
        if target is None:groups.append([label])
        else:target.append(label)
    solutions=[]
    h,w=rgb.shape[:2]
    for group in groups:
        group=sorted(group,key=lambda l:l['x'])
        if len(group)<4 or group[0]['value_m']!=0 or not any(l['has_unit'] for l in group):continue
        values=np.array([l['value_m'] for l in group]);xs=np.array([l['x'] for l in group])
        if np.any(np.diff(values)<=0) or np.any(np.diff(xs)<15):continue
        provisional=np.diff(values)/np.diff(xs)
        if provisional.std()/provisional.mean()>.18:continue
        baseline=int(np.median([l['record']['bbox'][3] for l in group]))
        y0,y1=max(0,baseline-2),min(h,baseline+36)
        x0,x1=max(0,int(xs.min()-26)),min(w,int(xs.max()+27))
        patch=rgb[y0:y1,x0:x1]
        gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
        ink=((gray<170)&(np.ptp(patch.astype(np.int16),axis=2)<65)).astype(np.uint8)
        vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((10,1),np.uint8))
        counts=vertical.sum(axis=0)
        ticks=[]
        for label in group:
            a,b=max(0,round(label['x']-x0-24)),min(len(counts),round(label['x']-x0+25))
            if b<=a:break
            peak=int(counts[a:b].max())
            if peak<10:break
            candidates=np.flatnonzero(counts[a:b]==peak)+a
            x=int(min(candidates,key=lambda x:abs(x+x0-label['x'])))+x0
            ticks.append(float(x))
        if len(ticks)!=len(group) or np.any(np.diff(ticks)<=0):continue
        xa,xb=int(ticks[0]-x0),int(ticks[-1]-x0)
        if xb<=xa or np.max(ink[:,xa:xb+1].mean(axis=1))<.7:continue
        scale,intercept=np.polyfit(ticks,values,1)
        residuals=values-(intercept+scale*np.asarray(ticks))
        if scale<=0 or max(abs(residuals))>max(.15,scale*5):continue
        solutions.append({'meters_per_pixel':float(scale),'offset_m':float(intercept),
            'ticks_px':ticks,'values_m':values.tolist(),'residuals_m':residuals.tolist(),
            'bbox':[x0,min(l['record']['bbox'][1] for l in group),x1,y1],
            'labels':[l['record'] for l in group],'method':'ocr_metric_labels_and_observed_ruler_ticks',
            'requires_review':True})
    if len(solutions)!=1:
        return None,{'reason':'no_verified_ruler' if not solutions else 'ambiguous_rulers','candidates':solutions}
    return solutions[0],{'reason':None,'candidates':solutions}


def apply_local_positions(wells,calibration,observation):
    if not observation or not wells:return None
    scale=observation['meters_per_pixel']
    origin=min(wells,key=lambda w:w['axis'][0][0])
    x0=origin['axis'][0][0]
    calibration['horizontal_m_per_px']=scale
    for well in wells:
        well['position']={'x_m':float((well['axis'][0][0]-x0)*scale),'y_m':0.,'crs':'local'}
    return {'origin_well_id':origin['id'],'origin_px':origin['axis'][0],
        'formula':'x_m = (collar_x_px - origin_x_px) * horizontal_m_per_px',
        'scope':'profile-local section coordinates; no geographic placement or azimuth',
        'requires_review':True}
