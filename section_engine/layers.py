"""Local contact candidates and provisional per-well intervals.

Contacts are geometric hypotheses. They are not classified as geological facts;
all intervals require review until the drawing semantics have been checked.
"""
from __future__ import annotations

import re

import cv2
import numpy as np


def find_contacts(rgb, axis, roi, exclude_boxes=(), rejected=None):
    """Project long, nearly horizontal dark segments to a straight well axis.

    Keep one-sided candidates too: a true boundary may terminate at a well.
    The two sides are exposed as evidence rather than turned into confidence.

    ``rejected`` when given receives one record per discarded segment with the
    reason code, so a missed boundary is attributable to a rule instead of
    being invisible in diagnostics.
    """
    log = rejected.append if rejected is not None else (lambda item: None)
    (xt, yt), (xb, yb) = axis[0], axis[-1]
    if yb <= yt:
        return []
    height, width = rgb.shape[:2]
    # Current detector supports nearly vertical axes, without assuming equal x.
    xmid = (xt + xb) / 2
    left = max(0, roi[0], int(xmid-300))
    right = min(width, roi[2], int(xmid+300))
    top = max(0, roi[1], int(yt+12))
    bottom = min(height, roi[3], int(yb-12)+1)
    if bottom <= top or right-left < 100:
        return []
    patch = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    neutral = np.ptp(patch.astype(np.int16), axis=2) < 65
    # Retain faint black contacts; colored geophysical/water lines are removed.
    ink = ((gray < 225) & neutral).astype(np.uint8)*255
    for box in exclude_boxes:
        x0,y0,x1,y1=box
        xa,ya=max(0,int(x0-left)-3),max(0,int(y0-top)-3)
        xx,yy=min(ink.shape[1],int(x1-left)+4),min(ink.shape[0],int(y1-top)+4)
        if xa<xx and ya<yy:
            ink[ya:yy,xa:xx]=0
    supported=cv2.dilate(ink,np.ones((3,3),np.uint8))
    raw=[]
    for side, xa, xx in [('L',left,int(xmid-35)),('R',int(xmid+45),right)]:
        xa,xx=max(left,xa),min(right,xx)
        if xx-xa<100:
            continue
        region=ink[:,xa-left:xx-left]
        edges=cv2.Canny(region,40,120)
        segments=cv2.HoughLinesP(edges,1,np.pi/1800,35,minLineLength=95,maxLineGap=12)
        if segments is None:
            continue
        for x1,y1,x2,y2 in segments[:,0]:
            x1,x2=float(x1+xa),float(x2+xa)
            y1,y2=float(y1+top),float(y2+top)
            dx=x2-x1
            if abs(dx)<95:
                log({'reason':'too_short','detector':'hough','point_px':[x1,y1],
                     'horizontal_span_px':abs(dx),'limit_px':95})
                continue
            slope=(y2-y1)/dx
            if abs(slope)>.8:
                log({'reason':'slope','detector':'hough','point_px':[x1,y1],
                     'slope':float(slope),'limit':0.8})
                continue
            # Intersect segment's line with the (possibly tilted) well axis.
            ax=(xb-xt)/(yb-yt)
            denominator=1-slope*ax
            if abs(denominator)<1e-6:
                log({'reason':'parallel_to_axis','detector':'hough','point_px':[x1,y1],
                     'slope':float(slope)})
                continue
            y=(y1+slope*(xt-ax*yt-x1))/denominator
            x=xt+ax*(y-yt)
            if not yt+12<y<yb-12:
                log({'reason':'outside_axis_span','detector':'hough','point_px':[x,y],
                     'axis_y_px':[yt,yb]})
                continue
            if min(abs(x-x1),abs(x-x2))>115:
                log({'reason':'gap_to_axis','detector':'hough','point_px':[x,y],
                     'gap_to_axis_px':float(min(abs(x-x1),abs(x-x2))),'limit_px':115})
                continue
            count=max(2,round(abs(dx)))
            xs=np.linspace(x1,x2,count);ys=np.linspace(y1,y2,count)
            xi=np.clip(np.round(xs-left).astype(int),0,ink.shape[1]-1)
            yi=np.clip(np.round(ys-top).astype(int),0,ink.shape[0]-1)
            fraction=float(np.mean(supported[yi,xi]>0))
            raw.append({'solid_fraction':fraction,'point_px':[float(x),float(y)],'side':side,
                        'segment':[[x1,y1],[x2,y2]],'slope':slope,
                        'length_px':float(np.hypot(dx,y2-y1))})
    groups=[]
    for record in sorted(raw,key=lambda r:r['point_px'][1]):
        if not groups or record['point_px'][1]-np.median([r['point_px'][1] for r in groups[-1]])>6:
            groups.append([record])
        else:
            groups[-1].append(record)
    contacts=[]
    for group in groups:
        # Collapse the two edges of the same stroke rather than counting them
        # as independent detections. Use one representative from each side.
        representatives=[]
        for side in ('L','R'):
            records=[r for r in group if r['side']==side]
            if records:
                representatives.append(max(records,key=lambda r:r['length_px']))
        ys=[r['point_px'][1] for r in representatives]
        y=float(np.mean(ys));x=float(xt+(xb-xt)*(y-yt)/(yb-yt))
        contacts.append({'point_px':[x,y],'support':'bilateral' if len(representatives)==2 else 'one_sided',
            'side_disagreement_px':float(max(ys)-min(ys)) if len(ys)>1 else None,
            'segments':representatives,'solid_fraction':max(r['solid_fraction'] for r in representatives),'requires_review':True})
    return contacts


def find_reference_lines(rgb, roi, records):
    """Recognize long horizontal elevation grid lines next to OCR Гор. labels.

    Length alone is insufficient: a horizontal geological contact can be long.
    Both the annotation and a nearby long stroke are required.
    """
    x0,y0,x1,y1=roi
    patch=rgb[y0:y1,x0:x1]
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    neutral=np.ptp(patch.astype(np.int16),axis=2)<65
    ink=((gray<225)&neutral).astype(np.uint8)
    length=max(100,round((x1-x0)*.65))
    # Colored curves can occlude a short piece of the elevation grid stroke.
    bridged=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,15),np.uint8))
    # A very wide morphology kernel is quadratic in the kernel width in some
    # OpenCV builds. Use a horizontal prefix sum to test whether each row has a
    # fully inked window of the same required length in linear time.
    prefix=np.pad(np.cumsum(bridged,axis=1,dtype=np.int32),((0,0),(1,0)))
    window_counts=prefix[:,length:]-prefix[:,:-length]
    rows=np.flatnonzero(np.any(window_counts>=length,axis=1))+y0
    groups=[]
    for y in rows:
        if not groups or y-groups[-1][-1]>3:groups.append([int(y)])
        else:groups[-1].append(int(y))
    output=[]
    for record in records:
        text=record['text'].lower().replace('о','o').replace('р','p')
        if not re.search(r'[гfgr]op[.\s]*\d{3,4}',text):continue
        box=record['bbox']
        for group in groups:
            y=float(np.median(group))
            if box[1]-3<=y<=box[3]+15:
                output.append({'y_px':y,'label':record,'method':'elevation_label_and_long_horizontal_stroke'})
    return output


def derived_field(fid, value, image_id, point, method):
    return {'id':fid,'value':value,'status':'missing' if value is None else 'needs_review',
        'confidence':None,'editable':False,'evidence':[{'image_id':image_id,'bbox':None,
        'point':list(point),'method':method,'raw_text':None,'inferred':True}]}


def empty_lithology(fid):
    return {'id':fid,'value':None,'status':'missing','confidence':None,'editable':True,'evidence':[]}


def contact_is_selected(contact):
    if contact.get('reference_line'):
        return False
    if 'selected_for_layers' in contact:
        return bool(contact['selected_for_layers'])
    return contact.get('solid_fraction', 1.) >= .9


def build_layers(well, contacts, calibration, markers_complete):
    """Build only bounded intervals; never invent an unobserved terminal layer."""
    if not markers_complete:
        return []
    axis=well['axis'];xt,yt=axis[0];xb,yb=axis[-1]
    if yb<=yt:
        return []
    points=[list(axis[0])]
    for c in sorted(contacts,key=lambda c:c['point_px'][1]):
        # Discontinuous strokes stay in diagnostics until reviewed. This
        # deliberately misses some dashed geological contacts rather than
        # turning every tectonic stroke into a separate lithological layer.
        if not contact_is_selected(c):
            continue
        x,y=c['point_px']
        if points[-1][1]+3<y<yb-3:
            points.append([float(x),float(y)])
    points.append(list(axis[-1]))
    scale=calibration.get('vertical_m_per_px')
    offset=calibration.get('vertical_offset_m')
    collar=well['collar_elevation_m']['value']
    # Anchor each well at its own labelled collar while sharing the fitted
    # scale. This avoids a fictitious nonzero depth at the collar from residuals.
    def values(point):
        if scale is None or offset is None or collar is None:
            return None,None
        depth=float(scale*(point[1]-yt))
        return depth,float(collar-depth)
    layers=[]
    for i,(top,bottom) in enumerate(zip(points,points[1:]),1):
        lid=f"{well['id']}-layer-{i}"
        td,tz=values(top);bd,bz=values(bottom)
        layer={'id':lid,'top_point_px':top,'bottom_point_px':bottom}
        for name,value,point in [('top_depth_m',td,top),('bottom_depth_m',bd,bottom),
                                  ('top_elevation_m',tz,top),('bottom_elevation_m',bz,bottom)]:
            layer[name]=derived_field(lid+'-'+name,value,well['image_id'],point,'collar_anchored_profile_scale')
        # Endpoints have directly read depths: do not replace them with a
        # slightly inconsistent fit. Interior contacts use the common scale.
        if i==len(points)-1:
            total=well['total_depth_m']['value']
            if total is not None and collar is not None:
                layer['bottom_depth_m']=derived_field(lid+'-bottom_depth_m',total,well['image_id'],bottom,'labelled_total_depth')
                layer['bottom_elevation_m']=derived_field(lid+'-bottom_elevation_m',collar-total,well['image_id'],bottom,'collar_minus_depth')
        layer['lithology_code']=empty_lithology(lid+'-lithology-code')
        layer['lithology_description']=empty_lithology(lid+'-lithology-description')
        layers.append(layer)
    # Inconsistent input/fit must not produce negative or reversed intervals.
    for layer in layers:
        a,b=layer['top_depth_m']['value'],layer['bottom_depth_m']['value']
        if a is not None and b is not None and a>=b:
            return []
    return layers


def sample_layer_patches_legacy(rgb, well, layer, contacts=(), roi=None):
    """Select inset patches and masks on both sides, avoiding the axis/curves.

    Bounding boxes alone do not prove the patch is within a sloping layer.
    Callers must review purity; narrow intervals may deliberately have no patch.
    """
    top,bottom=layer['top_point_px'],layer['bottom_point_px']
    if top is None or bottom is None:
        return []
    height,width=rgb.shape[:2];x=(top[0]+bottom[0])/2
    roi=[0,0,width,height] if roi is None else roi
    def slope_at(point,side):
        matches=[c for c in contacts if contact_is_selected(c) and abs(c['point_px'][1]-point[1])<2]
        if not matches:return 0.
        segments=matches[0]['segments']
        if not segments:return 0.
        preferred=[s['slope'] for s in segments if s['side']==side]
        return float(np.median(preferred or [s['slope'] for s in segments]))
    y0,y1=max(0,int(top[1]+8)),min(height,int(bottom[1]-8))
    if y1-y0<24:
        return []
    cy=(y0+y1)//2;ya=max(y0,cy-90);yb=min(y1,cy+90)
    patches=[]
    for key,side,xa,xb in [('L','L',int(x-300),int(x-70)),('R','R',int(x+100),int(x+330)),
                          ('L-outer','L',int(x-530),int(x-300)),('R-outer','R',int(x+330),int(x+560))]:
        xa,xb=max(0,roi[0],xa),min(width,roi[2],xb)
        if xb-xa<50:
            continue
        patch=rgb[ya:yb,xa:xb]
        v=patch.astype(np.int16)
        colored=(np.ptp(v,axis=2)>85)
        yy,xx=np.mgrid[ya:yb,xa:xb]
        top_y=top[1]+slope_at(top,side)*(xx-top[0])
        bottom_y=bottom[1]+slope_at(bottom,side)*(xx-bottom[0])
        within=(yy>top_y+5)&(yy<bottom_y-5)&(yy>=roi[1])&(yy<roi[3])
        valid=((~colored)&within).astype(np.uint8)*255
        patches.append({'key':key,'side':side,'bbox':[xa,ya,xb,yb],'image_rgb':patch,'valid_mask':valid,
                        'valid_fraction':float(np.mean(valid>0))})
    return patches


def boundary_y(contact, xs, anchor):
    """Follow a measured monotonic path, using side tangents only as fallback."""
    path = contact.get('boundary_path_px') or contact.get('trace', {}).get('path_px')
    if path:
        points = np.asarray(path, dtype=float)
        points = points[np.argsort(points[:, 0])]
        ys = np.interp(xs, points[:, 0], points[:, 1])
        supported = (xs >= points[0, 0]) & (xs <= points[-1, 0])
    else:
        ys = np.full(np.shape(xs), anchor[1], dtype=float)
        supported = np.zeros(np.shape(xs), dtype=bool)
    segments = contact.get('segments', [])
    for side, condition in [('L', xs < anchor[0]), ('R', xs >= anchor[0])]:
        slopes = [segment['slope'] for segment in segments if segment.get('side') == side and 'slope' in segment]
        if not slopes:
            slopes = [segment['slope'] for segment in segments if 'slope' in segment]
        fallback = anchor[1] + (float(np.median(slopes)) if slopes else 0.) * (xs-anchor[0])
        ys = np.where(condition & ~supported, fallback, ys)
    return ys


def sample_layer_patches(rgb, well, layer, contacts=(), roi=None, *, adaptive=True):
    """Take native-scale, disjoint windows following both actual boundary paths.

    Thin windows are not stretched: DINO tiling pads them on a white canvas.
    No sample is created without enough valid pixels and visible neutral ink.
    """
    if not adaptive:
        return sample_layer_patches_legacy(rgb, well, layer, contacts, roi)
    top, bottom = layer['top_point_px'], layer['bottom_point_px']
    if top is None or bottom is None or bottom[1]-top[1] < 7:
        return []
    height, width = rgb.shape[:2]
    roi = [0, 0, width, height] if roi is None else roi
    x = (top[0]+bottom[0])/2
    def contact_at(point):
        choices = [c for c in contacts if contact_is_selected(c) and abs(c['point_px'][1]-point[1]) < 2]
        return choices[0] if choices else {}
    upper, lower = contact_at(top), contact_at(bottom)
    # The inner gap avoids the shaft, numbers and borehole symbols. Farther
    # windows are spatially separate backup samples, never enlarged copies.
    windows = [('L-near', 'L', x-147, x-35), ('R-near', 'R', x+35, x+147),
               ('L-far', 'L', x-315, x-147), ('R-far', 'R', x+147, x+315)]
    patches = []
    for key, side, start, end in windows:
        xa, xb = max(0, roi[0], int(start)), min(width, roi[2], int(end))
        if xb-xa < 50:
            continue
        xs = np.arange(xa, xb, dtype=float)
        top_y, bottom_y = boundary_y(upper, xs, top), boundary_y(lower, xs, bottom)
        thickness = bottom_y-top_y
        margin = np.clip(.12*thickness, 2., 8.)
        usable = thickness-2*margin
        viable = usable >= 3
        if np.count_nonzero(viable) < 40:
            continue
        center = (top_y+bottom_y)/2
        half = np.minimum(90., np.maximum(0., usable/2))
        lo, hi = np.maximum(top_y+margin, center-half), np.minimum(bottom_y-margin, center+half)
        ya = max(0, roi[1], int(np.floor(np.min(lo[viable]))))
        yb = min(height, roi[3], int(np.ceil(np.max(hi[viable])))+1)
        if yb <= ya:
            continue
        image = rgb[ya:yb, xa:xb]
        yy = np.arange(ya, yb)[:, None]
        within = (yy > lo[None, :]) & (yy < hi[None, :]) & viable[None, :]
        neutral = np.ptp(image.astype(np.int16), axis=2) <= 62
        valid = within & neutral
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        ink = valid & (gray < 213)
        if valid.sum() < 250 or ink.sum() < 12:
            continue
        patches.append(dict(key=key, side=side, bbox=[xa, ya, xb, yb], image_rgb=image,
            valid_mask=valid.astype(np.uint8)*255, valid_fraction=float(valid.mean()),
            valid_area_px=int(valid.sum()), ink_pixels=int(ink.sum()),
            neutral_purity=float(valid.sum()/max(1, within.sum())),
            sampling='adaptive_boundary_following', margin_px=float(np.median(margin[viable]))))
    return patches
