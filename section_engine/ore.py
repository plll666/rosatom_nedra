"""Candidates from closed red/green ore contours under an explicit legend.

Color-to-grade mapping must be supplied by a catalog bound to this profile.
A None mapping explicitly requests unclassified geometric candidates only.
Empty output means no supported contour found, never proven absence of ore.

The drawing also carries a signed 5-parameter ore label per well
(top depth, bottom thickness... top depth, bottom depth, thickness,
content, mc). When OCR reads such a label it outranks the contour
geometry: depths are written by the geologist, not inferred from pixels.
"""
from __future__ import annotations

import re
import math

import cv2
import numpy as np

from .layers import derived_field, empty_lithology

# Boundary content from the organizer's own XLSX column header
# ("Урановые оруднения с бортовым содержанием 0.01% и более"). It classifies
# the label content; confirming it against legend appendix 23 stays manual.
ORE_BOUNDARY_CONTENT_PERCENT = 0.01

# Five non-negative decimal numbers separated by '-': кровля, подошва,
# мощность, содержание, mc. Comma decimals and spaces are accepted because
# OCR may emit either.
ORE_LABEL_RE = re.compile(
    r'^\s*(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)'
    r'\s*-\s*(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*$')


def parse_ore_label(text):
    """Parse a signed ore label; None when the text is not one.

    thickness_consistent compares the written thickness with подошва−кровля:
    a mismatch means OCR corrupted a digit, so the label must not be trusted
    for geometry without review.
    """
    match = ORE_LABEL_RE.match(text or '')
    if not match:
        return None
    top, bottom, thickness, content, mc = (
        float(value.replace(',', '.')) for value in match.groups())
    if not all(math.isfinite(v) for v in (top,bottom,thickness,content,mc)) or content>100:
        return None
    if not 0 <= top < bottom:
        return None
    return {'top_depth_m': top, 'bottom_depth_m': bottom,
            'thickness_m': thickness, 'content_percent': content, 'mc': mc,
            'thickness_consistent': abs(thickness - (bottom - top)) <= 0.1}


def grade_for_content(content_percent):
    """gte/lt by the boundary content; never inferred from contour color."""
    return ('gte_0_01_percent' if content_percent >= ORE_BOUNDARY_CONTENT_PERCENT
            else 'lt_0_01_percent')


def build_ore_label_interval(well, label, record, calibration, interval_index=1):
    """OreInterval straight from the signed label text (schema OreInterval)."""
    scale = calibration.get('vertical_m_per_px')
    collar = well['collar_elevation_m']['value']
    oid = well['id'] + '-ore-label' + ('' if interval_index==1 else f'-{interval_index}')
    x, yt = well['axis'][0]
    xb,yb=well['axis'][-1]

    def point(depth):
        # Depths are read, not fitted; the pixel point only exists when the
        # profile scale does. Otherwise the point stays null, never invented.
        if scale is None:return None
        y=float(yt+depth/scale)
        return [float(x+(xb-x)*(y-yt)/(yb-yt)) if yb>yt else float(x),y]

    def depth_field(name, value, edge):
        return {'id': oid + '-' + name, 'value': value, 'status': 'needs_review',
                'confidence': None, 'editable': False,
                'evidence': [{'image_id': well['image_id'], 'bbox': record['bbox'],
                              'point': None, 'method': 'rapidocr_ore_label',
                              'raw_text': record['text'], 'inferred': False}]+([
                              {'image_id':well['image_id'],'bbox':None,'point':point(value),
                               'method':'label_depth_to_axis_pixel','raw_text':None,'inferred':True}]
                              if point(value) is not None else [])}

    def elevation_field(name, depth, edge):
        value = None if collar is None else float(collar - depth)
        return {'id': oid + '-' + name, 'value': value,
                'status': 'missing' if value is None else 'needs_review',
                'confidence': None, 'editable': False,
                'evidence': [{'image_id': well['image_id'], 'bbox': None,
                              'point': point(depth),
                              'method': 'collar_minus_ore_label_depth',
                              'raw_text': None, 'inferred': True}]}

    top, bottom = label['top_depth_m'], label['bottom_depth_m']
    grade = empty_lithology(oid + '-grade')
    grade.update(value=grade_for_content(label['content_percent']),
                 status='needs_review', evidence=[{
                     'image_id': well['image_id'], 'bbox': record['bbox'],
                     'point': None, 'method': 'ore_label_content_vs_boundary',
                     'raw_text': record['text'], 'inferred': True}])
    return {'id': oid, 'top_point_px': point(top), 'bottom_point_px': point(bottom),
            'top_depth_m': depth_field('top_depth', top, 'top'),
            'bottom_depth_m': depth_field('bottom_depth', bottom, 'bottom'),
            'top_elevation_m': elevation_field('top_elevation', top, 'top'),
            'bottom_elevation_m': elevation_field('bottom_elevation', bottom, 'bottom'),
            'grade_class': grade}


def detect_ore_zones(rgb,roi,color_grades):
    x0,y0,x1,y1=roi
    patch=rgb[y0:y1,x0:x1];p=patch.astype(np.int16)
    masks={'red':((p[:,:,0]>p[:,:,1]+35)&(p[:,:,0]>p[:,:,2]+25)&(p[:,:,0]>100)),
           'green':((p[:,:,1]>p[:,:,0]+20)&(p[:,:,1]>p[:,:,2]+15)&(p[:,:,1]>70))}
    zones=[]
    for color,grade in color_grades.items():
        if color not in masks or grade not in (None,'lt_0_01_percent','gte_0_01_percent'):
            raise ValueError('Unsupported ore color/grade in catalog')
        mask=masks[color].astype('uint8')*255
        # Close only tiny interruptions such as antialiased contour strokes.
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for index,contour in enumerate(contours):
            # A hole enclosed by a colored stroke is stronger evidence than a
            # filled red trace. Only holes are turned into zone hypotheses.
            if hierarchy[0,index,3]<0:
                continue
            x,y,w,h=cv2.boundingRect(contour)
            area=float(cv2.contourArea(contour))
            if w<120 or h<6 or w/max(h,1)<4 or area<150:
                continue
            polygon=(contour[:,0,:]+[x0,y0]).astype(float).tolist()
            zones.append({'color':color,'grade_class':grade,'polygon_px':polygon,
                'bbox':[int(x+x0),int(y+y0),int(x+w+x0),int(y+h+y0)],
                'method':'closed_color_contour','requires_review':True})
    return zones


def intersect_zone(zone,well):
    """Intersect a polygon with a near-vertical well, retaining disjoint runs."""
    (xt,yt),(xb,yb)=well['axis'][0],well['axis'][1]
    if yb<=yt:
        return []
    polygon=np.asarray(zone['polygon_px'],np.float32)
    start=max(yt,zone['bbox'][1]);stop=min(yb,zone['bbox'][3])
    if stop<=start:
        return []
    # One original pixel sampling; error near endpoints is approximately 1 px.
    ys=np.arange(np.ceil(start),np.floor(stop)+1,dtype=float)
    inside=[]
    for y in ys:
        x=xt+(xb-xt)*(y-yt)/(yb-yt)
        inside.append(cv2.pointPolygonTest(polygon,(float(x),float(y)),False)>=0)
    runs=[];begin=None
    for i,flag in enumerate([*inside,False]):
        if flag and begin is None:begin=i
        if not flag and begin is not None:
            end=i-1
            if ys[end]-ys[begin]>=2:
                points=[]
                for y in (ys[begin],ys[end]):
                    points.append([float(xt+(xb-xt)*(y-yt)/(yb-yt)),float(y)])
                runs.append(points)
            begin=None
    return runs


def build_ore_intervals(well,zones,calibration):
    output=[]
    scale=calibration.get('vertical_m_per_px');collar=well['collar_elevation_m']['value']
    for zone_index,zone in enumerate(zones):
        for run_index,(top,bottom) in enumerate(intersect_zone(zone,well)):
            oid=f"{well['id']}-ore-{zone_index+1}-{run_index+1}"
            item={'id':oid,'top_point_px':top,'bottom_point_px':bottom}
            for edge,point in [('top',top),('bottom',bottom)]:
                depth=None if scale is None else float(scale*(point[1]-well['axis'][0][1]))
                z=None if depth is None or collar is None else float(collar-depth)
                item[edge+'_depth_m']=derived_field(oid+'-'+edge+'-depth',depth,well['image_id'],point,'ore_contour_profile_scale')
                item[edge+'_elevation_m']=derived_field(oid+'-'+edge+'-elevation',z,well['image_id'],point,'ore_contour_profile_scale')
            grade=empty_lithology(oid+'-grade')
            if zone['grade_class'] is not None:
                grade.update(value=zone['grade_class'],status='needs_review',evidence=[{
                    'image_id':well['image_id'],'bbox':zone['bbox'],'point':None,
                    'method':'explicit_legend_color','raw_text':zone['color'],'inferred':True}])
            item['grade_class']=grade
            output.append(item)
    return output
