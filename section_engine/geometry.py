"""Marker localization and robust vertical calibration without training."""
from __future__ import annotations

import numpy as np
import cv2


def refine_straight_axis(rgb, axis_x, top, bottom, marker_boxes=()):
    """Fit a slightly tilted dark shaft, gated by endpoint markers and support.

    A coarse x column is not a measured vertical shaft. Retain it if a fitted
    line lacks observed support or contradicts a supplied endpoint cap.
    """
    h,w=rgb.shape[:2]
    if bottom-top<80:return None
    x0,x1=max(0,int(axis_x-65)),min(w,int(axis_x+66))
    y0,y1=max(0,int(top+8)),min(h,int(bottom-8))
    if y1-y0<60:return None
    patch=rgb[y0:y1,x0:x1]
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    ink=((gray<140)&(np.ptp(patch.astype(np.int16),axis=2)<65)).astype(np.uint8)*255
    lines=cv2.HoughLinesP(cv2.Canny(ink,40,120),1,np.pi/1800,40,
        minLineLength=max(40,int((y1-y0)*.25)),maxLineGap=25)
    if lines is None:return None
    supported=cv2.dilate(ink,np.ones((1,5),np.uint8))
    ys=np.arange(y0,y1,3,dtype=float)
    def support(slope,intercept):
        xs=np.round(intercept+slope*ys).astype(int)-x0
        valid=(xs>=0)&(xs<supported.shape[1])
        return float(np.mean(valid & (supported[(ys-y0).astype(int),np.clip(xs,0,supported.shape[1]-1)]>0)))
    coarse_support=support(0,float(axis_x));candidates=[]
    for xa,ya,xb,yb in lines[:,0]:
        if abs(yb-ya)<40:continue
        slope=float((xb-xa)/(yb-ya))
        if abs(slope)>np.tan(np.deg2rad(20)):continue
        intercept=float(xa+x0-slope*(ya+y0))
        ends=[[float(intercept+slope*y),float(y)] for y in (top,bottom)]
        if any(abs(p[0]-axis_x)>65 for p in ends):continue
        if any(not box[0]-4<=point[0]<=box[2]+4 for point,box in zip(ends,marker_boxes)):continue
        fraction=support(slope,intercept)
        if fraction<.7 or fraction<coarse_support+.04:continue
        candidates.append((fraction,slope,intercept))
    if not candidates:return None
    best=max(candidates,key=lambda c:c[0]);mid=(top+bottom)/2
    compatible=[c for c in candidates if c[0]>=best[0]-.03 and abs(c[1]-best[1])<.01
        and abs((c[2]+c[1]*mid)-(best[2]+best[1]*mid))<4]
    slope=float(np.mean([c[1] for c in compatible]));intercept=float(np.mean([c[2] for c in compatible]))
    observed=[]
    for y in ys:
        center=int(round(intercept+slope*y))-x0
        a,b=max(0,center-7),min(ink.shape[1],center+8)
        if b<=a:continue
        columns=np.flatnonzero(ink[int(y-y0),a:b]>0)+a
        if 1<=len(columns)<=8:observed.append([y,float(np.median(columns)+x0)])
    if len(observed)>=20:
        samples=np.asarray(observed)
        fitted_slope,fitted_intercept=np.polyfit(samples[:,0],samples[:,1],1)
        keep=abs(samples[:,1]-(fitted_intercept+fitted_slope*samples[:,0]))<=3
        if keep.sum()>=20:
            fitted_slope,fitted_intercept=np.polyfit(samples[keep,0],samples[keep,1],1)
            if abs(fitted_slope)<=np.tan(np.deg2rad(20)) and support(fitted_slope,fitted_intercept)>=.7:
                slope,intercept=float(fitted_slope),float(fitted_intercept)
    ends=[[float(intercept+slope*y),float(y)] for y in (top,bottom)]
    if any(not box[0]-4<=point[0]<=box[2]+4 for point,box in zip(ends,marker_boxes)):return None
    return {'axis':ends,
        'observed_support':support(slope,intercept),'coarse_support':coarse_support,
        'dx_per_dy':slope,'method':'dark_shaft_fit_with_marker_gates','requires_review':True}


def find_marker(rgb, axis_x, label_bbox, kind):
    """Find a short dark horizontal cap near an automatically read label.

    Returns None rather than treating a text location as a measured marker.
    Tolerances are provisional original-pixel settings for the current scans.
    """
    height, width = rgb.shape[:2]
    label_height=max(10.,label_bbox[3]-label_bbox[1])
    if kind == 'collar':
        ya, yb = label_bbox[3], label_bbox[3] + max(80,label_height*5)
        expected_y = label_bbox[3] + max(12,label_height*.95)
    else:
        ya, yb = label_bbox[1] - max(65,label_height*4), label_bbox[1] + 8
        expected_y = label_bbox[1] - max(10,label_height*.65)
    xa, xb = max(0, int(axis_x - 65)), min(width, int(axis_x + 65))
    ya, yb = max(0, int(ya)), min(height, int(yb))
    patch = rgb[ya:yb, xa:xb]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    neutral = np.ptp(patch.astype(np.int16), axis=2) < 75
    if kind=='collar':
        # The closed upward triangle is a stronger collar observation than
        # a nearby rock-hatching dash, especially on low-DPI scans.
        triangles=[]
        contours,_=cv2.findContours(((gray<200)&neutral).astype(np.uint8)*255,
            cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            perimeter=cv2.arcLength(contour,True)
            if perimeter<20:continue
            polygon=cv2.approxPolyDP(contour,.065*perimeter,True)[:,0,:]
            if len(polygon)!=3:continue
            x,y,ww,hh=cv2.boundingRect(polygon)
            if not 7<=ww<=label_height*2 or not 9<=hh<=label_height*3 or not .35<=ww/hh<=1.8:continue
            ordered=sorted(polygon.tolist(),key=lambda p:p[1]);apex=ordered[0];base=ordered[1:]
            if abs(base[0][1]-base[1][1])>max(3,hh*.2) or min(p[1] for p in base)-apex[1]<hh*.55:continue
            cx=float((base[0][0]+base[1][0])/2+xa);cy=float((base[0][1]+base[1][1])/2+ya+1)
            if abs(cx-axis_x)>max(30,label_height):continue
            triangles.append({'point_px':[cx,cy],'bbox':[int(x+xa-1),int(cy-2),int(x+xa+ww+1),int(cy+2)],
                'crosses_axis':True,'penalty':abs(cy-expected_y),'method':'closed_collar_triangle'})
        if triangles:return min(triangles,key=lambda item:item['penalty'])
    ink = ((gray < 145) & neutral).astype('uint8') * 255
    minimum=max(8,min(17,round(label_height*.55)))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,minimum),np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(horizontal)
    options = []
    for x, y, w, h, area in stats[1:]:
        left, right = x + xa, x + xa + w
        cy = float(y + ya + h / 2)
        if not (minimum <= w <= (130 if kind == 'collar' else 100) and h <= 12 and w/max(h, 1) >= 3):
            continue
        if not (left <= axis_x + 5 and right >= axis_x - 5):
            continue
        # A cap crossing the axis is stronger evidence than a nearby glyph.
        crossing = left < axis_x - 4 and right > axis_x + 4
        penalty = abs(cy - expected_y) + (0 if crossing else 35)
        options.append({'point_px': [float(axis_x), cy],
                        'bbox': [int(left), int(y+ya), int(right), int(y+ya+h)],
                        'crosses_axis': bool(crossing), 'penalty': float(penalty)})
    if options:
        return min(options, key=lambda item:item['penalty'])
    if kind == 'bottom':
        return _find_terminal_cap(rgb, axis_x, label_bbox, (xa, ya, xb, yb), expected_y)
    return None


def _find_terminal_cap(rgb, axis_x, label_bbox, window, expected_y):
    """Recover a faint/slanted cap only where a supported shaft terminates.

    Horizontal opening misses one-pixel caps tilted by a few degrees. Unlike
    relaxing that opening globally, this fallback checks the vertical shaft
    ABOVE the cap and its absence BELOW, outside the depth-label bounding box.
    A neighbouring hatch dash or a geological line crossing a continuing shaft
    therefore does not establish a measured endpoint.
    """
    xa, ya, xb, yb = window
    patch = rgb[ya:yb, xa:xb]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    ink = ((gray < 190) & (np.ptp(patch.astype(np.int16),axis=2)<75)).astype(np.uint8)
    lines = cv2.HoughLinesP(ink*255, 1, np.pi/720, 8, minLineLength=10, maxLineGap=2)
    segments=[] if lines is None else lines[:,0].astype(float).tolist()
    contrast=gray.copy()
    contrast[np.ptp(patch.astype(np.int16),axis=2)>=75]=255
    lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(contrast)[0]
    if lsd is not None:
        segments.extend(lsd[:,0].tolist())
    options=[]
    for x1,y1,x2,y2 in segments:
        if x1>x2:x1,x2,y1,y2=x2,x1,y2,y1
        span=float(x2-x1)
        if not 10<=span<=70 or abs(y2-y1)>span*.22:
            continue
        if not x1+xa <= axis_x+8 or not x2+xa >= axis_x-8:
            continue
        slope=float((y2-y1)/span)
        # LSD measures a stroke edge. Move to observed neutral ink, retaining
        # only the small normal displacement needed to center that same cap.
        sample_x=np.arange(int(np.ceil(x1)),int(np.floor(x2))+1)
        if not len(sample_x):continue
        sample_y=y1+slope*(sample_x-x1)
        offsets=np.arange(-2,3)
        support=[]
        for offset in offsets:
            iy=np.clip(np.rint(sample_y+offset).astype(int),0,ink.shape[0]-1)
            ix=np.clip(sample_x,0,ink.shape[1]-1)
            support.append(float(ink[iy,ix].mean()))
        best_offset=int(offsets[int(np.argmax(support))])
        if max(support)<.65:continue
        y1+=best_offset;y2+=best_offset
        # Allow a coarse axis to be several pixels off the true shaft.
        lo=int(np.ceil(max(x1+3,round(axis_x-xa)-12)))
        hi=int(np.floor(min(x2-3,round(axis_x-xa)+12)))
        for x in range(lo,hi+1):
            y=float(y1+slope*(x-x1))
            cy=y+ya
            # Need an observed interval below the cap before the printed label.
            below_end=min(int(y+16),int(label_bbox[1]-ya-3),ink.shape[0])
            above_start=max(0,int(y-28)); above_end=int(y-4)
            below_start=int(y+4)
            if above_end-above_start<16 or below_end-below_start<7:
                continue
            col=ink[:,max(0,x-1):min(ink.shape[1],x+2)].max(axis=1)
            above=float(col[above_start:above_end].mean())
            below=float(col[below_start:below_end].mean())
            if above<.8 or below>.2:
                continue
            # A long geological line fragmented by Hough is not a short cap.
            row0=max(0,int(y)-2); row1=min(ink.shape[0],int(y)+3)
            corridor=ink[row0:row1].max(axis=0)
            left=x;right=x
            while left>0 and corridor[left-1]:left-=1
            while right+1<len(corridor) and corridor[right+1]:right+=1
            if right-left>80:
                continue
            penalty=abs(cy-expected_y)+abs(x+xa-axis_x)*.2+(1-above)*20+below*20
            options.append(dict(point_px=[float(x+xa),cy],
                bbox=[int(x1+xa),int(min(y1,y2)+ya-1),int(x2+xa+1),int(max(y1,y2)+ya+2)],
                crosses_axis=bool(x1+xa<x+xa-3 and x2+xa>x+xa+3),
                penalty=float(penalty),method='terminal_shaft_and_slanted_cap',
                shaft_support_above=above,shaft_support_below=below,cap_slope=slope))
    return min(options,key=lambda c:c['penalty']) if options else None


def fit_calibration(anchors, min_tolerance_m=0.6):
    """Pair-consensus fit, z=offset-scale*y; independent wells required.

    Returns fit diagnostics separately from the public Calibration schema.
    Confidence is deliberately not presented as a probability.
    """
    if len(anchors) < 4 or len({a['well_id'] for a in anchors}) < 2:
        return None
    y = np.asarray([a['point_px'][1] for a in anchors], dtype=float)
    z = np.asarray([a['elevation_m'] for a in anchors], dtype=float)
    # Pixel quantization and scan quality can dominate sub-metre residuals.
    candidates=[]
    for i in range(len(y)):
        for j in range(i+1, len(y)):
            if abs(y[i]-y[j]) < 100:
                continue
            slope=(z[j]-z[i])/(y[j]-y[i])
            if slope >= 0:
                continue
            offset=z[i]-slope*y[i]
            errors=np.abs(offset+slope*y-z)
            tolerance=max(min_tolerance_m, abs(slope)*6)
            inside=errors<=tolerance
            if inside.sum()<4 or len({anchors[k]['well_id'] for k in np.flatnonzero(inside)})<2:
                continue
            candidates.append((int(inside.sum()),-float(np.median(errors[inside])),inside))
    if not candidates:
        return None
    inside=max(candidates,key=lambda c:c[:2])[2]
    slope,offset=np.polyfit(y[inside],z[inside],1)
    if slope>=0:
        return None
    errors=offset+slope*y-z
    return {'offset_m':float(offset),'meters_per_pixel':float(-slope),
            'inlier_mask':inside.tolist(),'residuals_m':errors.tolist(),
            'mae_m':float(np.mean(np.abs(errors[inside]))),
            'max_error_m':float(np.max(np.abs(errors[inside]))),
            'inliers':int(inside.sum()),'total':len(anchors)}
