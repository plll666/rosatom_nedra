"""First integration baseline. Manual profile ROI; automatic OCR windows.

No ground-truth labels or per-well coordinates are used during extraction.
Contact/layer and ore candidates are partial; every automatic stage requires review.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .geometry import find_marker, fit_calibration, refine_straight_axis
from .water import read_water
from .layers import find_reference_lines, find_contacts, build_layers, sample_layer_patches, contact_is_selected
from .contact_tracing import find_contacts_lsd, find_contacts_hybrid
from .lithology import load_catalog, classify_layer
from .ore import detect_ore_zones, build_ore_intervals, parse_ore_label, build_ore_label_interval
from .ore_assignment import assign_ore_labels
from .boundary_paths import find_contacts_traced
from .profile_contacts import find_profile_chains, intersect_profile_chains, merge_profile_contacts
from .contact_provenance import filter_colored_contacts
from .dotted_contacts import find_dotted_chains, intersect_dotted_chains
from .dashed_contacts import find_dash_chains, intersect_dash_chains
from .horizontal import infer_horizontal_scale,apply_local_positions,propose_ruler_windows
from .numeric_recovery import recover_depth_records
from .caption_axes import augment_axes_from_captions
from .contact_context import attach_boundary_paths, refine_contact_selection
from .observed_strokes import merge_observed_strokes


def find_axes(rgb, roi):
    x0, y0, x1, y1 = roi
    small = cv2.resize(rgb[y0:y1, x0:x1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    sx, sy = small.shape[1] / (x1-x0), small.shape[0] / (y1-y0)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    ink = ((gray < 150) & (np.ptp(small.astype(np.int16), axis=2) < 85)).astype('uint8') * 255
    mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((60, 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for x, y, w, h, area in stats[1:]:
        if h / sy < 180 or w / max(h, 1) > .12:
            continue
        candidates.append({'x':float((x+w/2)/sx+x0), 'top':float(y/sy+y0),
                           'bottom':float((y+h)/sy+y0), 'length':float(h/sy)})
    edges=cv2.Canny(gray,50,150)
    lines=cv2.HoughLinesP(edges,1,np.pi/1800,50,minLineLength=225,maxLineGap=20)
    for xa,ya,xb,yb in ([] if lines is None else lines[:,0]):
        if abs(xb-xa)/max(abs(yb-ya),1)>np.tan(np.deg2rad(4)):
            continue
        candidates.append({'x':float((xa+xb)/2/sx+x0),
            'top':float(min(ya,yb)/sy+y0),'bottom':float(max(ya,yb)/sy+y0),
            'length':float(abs(yb-ya)/sy)})
    # A one-pixel shaft in a 150-dpi scan can disappear under area averaging.
    # Preserve neutral stroke minima before reducing and add faint/short
    # candidates. OCR + collar pairing remains the confirmation gate.
    original=rgb[y0:y1,x0:x1]
    raw_full_gray=cv2.cvtColor(original,cv2.COLOR_RGB2GRAY)
    full_gray=raw_full_gray.copy()
    full_gray[np.ptp(original.astype(np.int16),axis=2)>85]=255
    pooled=cv2.erode(full_gray,np.ones((2,2),np.uint8))
    faint=cv2.resize(pooled,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
    faint_ink=(faint<225).astype(np.uint8)*255
    vertical=cv2.morphologyEx(faint_ink,cv2.MORPH_OPEN,np.ones((30,1),np.uint8))
    _,_,faint_stats,_=cv2.connectedComponentsWithStats(vertical)
    for x,y,ww,hh,area in faint_stats[1:]:
        if hh/sy<80 or ww/max(hh,1)>.12:continue
        candidates.append({'x':float((x+ww/2)/sx+x0),'top':float(y/sy+y0),
            'bottom':float((y+hh)/sy+y0),'length':float(hh/sy),'source':'faint_neutral_shaft'})
    # Do not run Hough on faint text/hatching fragments: it can dominate runtime
    # on full-page panels. The opened vertical mask above preserves connected
    # faint shafts, while the full-resolution LSD pass below recovers tilted
    # contrast lines. OCR pairing remains the acceptance gate.
    contrast_lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(raw_full_gray)[0]
    for xa,ya,xb,yb in [] if contrast_lines is None else contrast_lines[:,0]:
        if abs(yb-ya)<80 or abs(xb-xa)/abs(yb-ya)>np.tan(np.deg2rad(20)):continue
        candidates.append({'x':float((xa+xb)/2+x0),'top':float(min(ya,yb)+y0),
            'bottom':float(max(ya,yb)+y0),'length':float(abs(yb-ya)),'source':'contrast_line_axis'})
    groups = []
    for c in sorted(candidates, key=lambda c:c['x']):
        if not groups or c['x']-groups[-1][0]['x'] > 60:
            groups.append([c])
        else:
            groups[-1].append(c)
    axes=[]
    for group in groups:
        longest=max(group,key=lambda c:c['length'])
        axes.append({**longest,'top':min(c['top'] for c in group),
                     'bottom':max(c['bottom'] for c in group)})
    return merge_axis_candidates(axes)


def merge_axis_candidates(candidates):
    """Different fragments of one shaft must not become duplicate OCR jobs."""
    merged=[]
    for candidate in sorted(candidates,key=lambda c:-c['length']):
        target=None
        for old in merged:
            overlap=min(old['bottom'],candidate['bottom'])-max(old['top'],candidate['top'])
            if abs(old['x']-candidate['x'])<40 and overlap>.6*min(old['bottom']-old['top'],candidate['bottom']-candidate['top']):
                target=old;break
        if target is None:merged.append(dict(candidate))
        else:
            target['top']=min(target['top'],candidate['top'])
            target['bottom']=max(target['bottom'],candidate['bottom'])
    return sorted(merged,key=lambda c:c['x'])


def read_window(engine, rgb, bbox, scale=1.):
    h,w = rgb.shape[:2]
    x0,y0,x1,y1 = [int(round(v)) for v in bbox]
    x0,y0,x1,y1 = max(0,x0),max(0,y0),min(w,x1),min(h,y1)
    if x0>=x1 or y0>=y1:
        return []
    crop=rgb[y0:y1,x0:x1]
    if scale!=1.:
        crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    output, _ = engine(cv2.cvtColor(crop,cv2.COLOR_RGB2BGR), use_cls=False)
    records=[]
    for points,text,score in output or []:
        points=np.asarray(points)/scale+[x0,y0]
        records.append({'text':text,'score':float(score),
                        'bbox':[float(points[:,0].min()),float(points[:,1].min()),
                                float(points[:,0].max()),float(points[:,1].max())]})
    return records


def select_record(records, kind, axis_x, endpoint, min_y=None):
    options=[]
    for record in records:
        text=record['text'].replace(' ','').replace(',','.')
        pattern=r'\d{1,6}[A-Za-zА-Яа-я]?' if kind=='number' else r'-?\d+\.\d+'
        # Whole-token parsing avoids treating 1145.50 as well number 1145.
        if not re.fullmatch(pattern,text):
            continue
        value=text if kind=='number' else float(text)
        if kind=='depth' and not 1<=value<=2000:
            continue
        box=record['bbox']; cx=(box[0]+box[2])/2; cy=(box[1]+box[3])/2
        if min_y is not None and cy<min_y:
            continue
        if kind=='number' and cy>endpoint+25:
            continue
        penalty=abs(cx-axis_x)+.3*abs(cy-endpoint)
        options.append((penalty,record,value))
    return min(options,key=lambda item:item[0])[1:] if options else (None,None)


def make_field(fid, value=None, record=None, editable=True):
    evidence=[] if record is None else [{'image_id':'image-1','bbox':record['bbox'],
        'point':None,'method':record.get('method','rapidocr_auto_window'),
        'raw_text':record.get('source_text',record['text']),'inferred':False}]
    return {'id':fid,'value':value,'status':'missing' if value is None else 'needs_review',
            'confidence':record['score'] if record else None,'editable':editable,'evidence':evidence}


def extract(rgb, roi, engine, *, catalog=None, legend_id=None, contact_method='hybrid',
            ruler_panel_bbox=None,document_cache=None,axis_seeds=None,layer_classifier=None,refine_boundaries=True,adaptive_patches=True,
            merge_strokes=False):
    if contact_method not in ('profile_dashed', 'profile_dotted', 'profile', 'traced', 'hybrid', 'lsd', 'hough'):
        raise ValueError('Unsupported contact method')
    if catalog is not None and (not legend_id or catalog['legend_id']!=legend_id):
        raise ValueError('Explicit profile legend_id must match the selected catalog')
    candidates=find_axes(rgb,roi)
    candidates,caption_diagnostics=augment_axes_from_captions(rgb,roi,engine,candidates)
    seed_rejections=[]
    if axis_seeds:
        tolerance=60.
        kept=[]
        for candidate in candidates:
            nearest=min(axis_seeds,key=lambda sx:abs(candidate['x']-sx))
            if abs(candidate['x']-nearest)<=tolerance:
                candidate['profile_seed_x']=nearest
                kept.append(candidate)
            else:
                seed_rejections.append({'x':candidate['x'],'nearest_seed_x':nearest,
                                        'distance_px':abs(candidate['x']-nearest),
                                        'reason':'outside_profile_axis_seeds'})
        candidates=kept
    wells=[]; diagnostics=[]; issues=[]; anchors=[]
    for index,c in enumerate(candidates):
        x,top,bottom=c['x'],c['top'],c['bottom']
        headers=c.get('caption_records') or read_window(engine,rgb,[x-180,max(0,roi[1]-200),x+180,top+65])
        footers=read_window(engine,rgb,[x-120,bottom-240,x+120,min(roi[3]+150,bottom+180)])
        id_record,number=select_record(headers,'number',x,top)
        collar_records=headers
        if id_record:
            id_bottom=id_record['bbox'][3]
            collar_records=[r for r in headers if id_bottom-5 <= (r['bbox'][1]+r['bbox'][3])/2 <= id_bottom+100
                            and abs((r['bbox'][0]+r['bbox'][2])/2-x)<160]
        collar_record,collar=select_record(collar_records,'collar',x,top)
        if number is None or collar is None:
            # A grid/curve segment can start above the actual collar. Search
            # below it too, accepting only an ID followed by an elevation.
            recovery=read_window(engine,rgb,[x-180,max(0,roi[1]-200),x+180,min(bottom,top+650)])
            pairs=[]
            for record in recovery:
                text=record['text'].replace(' ','')
                if not re.fullmatch(r'\d{1,6}[A-Za-zА-Яа-я]?',text):
                    continue
                below=[r for r in recovery if record['bbox'][3]-5 <= (r['bbox'][1]+r['bbox'][3])/2 <= record['bbox'][3]+100
                       and abs((r['bbox'][0]+r['bbox'][2])/2-x)<160]
                cr,cv=select_record(below,'collar',x,record['bbox'][3])
                if cr:
                    penalty=abs((record['bbox'][0]+record['bbox'][2])/2-x)+.1*abs(record['bbox'][1]-top)
                    pairs.append((penalty,record,text,cr,cv))
            if pairs:
                _,id_record,number,collar_record,collar=min(pairs,key=lambda p:p[0])
                headers=recovery
        min_depth_y=collar_record['bbox'][3]+20 if collar_record else None
        depth_record,depth=select_record(footers,'depth',x,bottom,min_depth_y)
        if depth is None:
            extra=read_window(engine,rgb,[x-120,bottom-240,x+120,min(roi[3]+150,bottom+400)])
            depth_record,depth=select_record(extra,'depth',x,bottom,min_depth_y)
            footers=extra
        if depth is None:
            recovered=recover_depth_records(engine,rgb,footers)
            depth_record,depth=select_record(recovered,'depth',x,bottom,min_depth_y)
            footers=footers+recovered
        if depth is None:
            # Italic total-depth captions are small and often lie beside dense
            # hatching; enlarge only the local endpoint window for a second read.
            local=read_window(engine,rgb,[x-120,max(roi[1],bottom-120),
                x+100,min(roi[3]+80,bottom+350)],scale=2.)
            depth_record,depth=select_record(local,'depth',x,bottom,min_depth_y)
            footers=footers+local
        accepted=number is not None and collar is not None
        diagnostics.append({**c,'headers':headers,'footers':footers,'number':number,
                            'collar':collar,'depth':depth,'accepted':accepted})
        if not accepted:
            issues.append({'id':f'issue-candidate-{index}','severity':'warning',
                           'code':'UNCONFIRMED_AXIS','message':'Кандидат оси без подтверждённых подписей',
                           'target_id':'profile-1'})
            continue
        wid=f'well-{index+1}'
        collar_marker=find_marker(rgb,x,collar_record['bbox'],'collar')
        if collar_marker is None:
            label_x=(collar_record['bbox'][0]+collar_record['bbox'][2])/2
            if abs(label_x-x)<180:collar_marker=find_marker(rgb,label_x,collar_record['bbox'],'collar')
        bottom_marker=find_marker(rgb,x,depth_record['bbox'],'bottom') if depth_record else None
        if bottom_marker is None and depth_record:
            label_x=(depth_record['bbox'][0]+depth_record['bbox'][2])/2
            if abs(label_x-x)<180:bottom_marker=find_marker(rgb,label_x,depth_record['bbox'],'bottom')
        diagnostics[-1]['collar_marker']=collar_marker
        diagnostics[-1]['bottom_marker']=bottom_marker
        if collar_marker:
            top=collar_marker['point_px'][1]

        if bottom_marker:
            bottom=bottom_marker['point_px'][1]

        if top>=bottom:
            issues.append({'id':wid+'-marker-order','severity':'error','code':'INVALID_MARKERS',
                'message':'Маркеры устья и забоя имеют неверный порядок','target_id':wid})
            top,bottom=c['top'],c['bottom']
            collar_marker=bottom_marker=None
        axis=[[x,top],[x,bottom]]
        shaft_fit=None
        if collar_marker and bottom_marker:
            shaft_fit=refine_straight_axis(rgb,x,top,bottom,[collar_marker['bbox'],bottom_marker['bbox']])
            if shaft_fit:
                axis=shaft_fit['axis']
                collar_marker['point_px']=axis[0]
                bottom_marker['point_px']=axis[-1]
        diagnostics[-1]['shaft_fit']=shaft_fit
        for kind,marker,value in [('collar',collar_marker,collar),('bottom',bottom_marker,None if depth is None else collar-depth)]:
            if marker and value is not None:
                anchors.append({'well_id':wid,'kind':kind,'point_px':marker['point_px'],'elevation_m':value})
        diagnostics[-1]['refined_axis']=axis
        well={'id':wid,'profile_id':'profile-1','image_id':'image-1','axis':axis,
              'number':make_field(wid+'-number',number,id_record),
              'collar_elevation_m':make_field(wid+'-collar',collar,collar_record),
              'total_depth_m':make_field(wid+'-depth',depth,depth_record),
              'bottom_elevation_m':make_field(wid+'-bottom',editable=False),
              'water_depth_m':make_field(wid+'-water-depth'),
              'water_elevation_m':make_field(wid+'-water-elevation',editable=False),
              'position':{'x_m':None,'y_m':None,'crs':'local'},
              'layers_status':'not_processed','ore_status':'not_processed','layers':[],'ore_intervals':[]}
        for field_name,marker in [('collar_elevation_m',collar_marker),('total_depth_m',bottom_marker)]:
            if marker:
                well[field_name]['evidence'].append({'image_id':'image-1','bbox':marker['bbox'],
                    'point':marker['point_px'],'method':marker.get('method','dark_horizontal_marker'),'raw_text':None,'inferred':False})
        if not collar_marker or not bottom_marker:
            issues.append({'id':wid+'-missing-marker','severity':'warning','code':'MARKER_MISSING',
                'message':'Один из концов оси приблизительный: маркер не найден','target_id':wid})
        if depth is not None:
            well['bottom_elevation_m']['value']=collar-depth
            well['bottom_elevation_m']['status']='needs_review'
            well['bottom_elevation_m']['evidence']=[{'image_id':'image-1','bbox':None,'point':None,
                 'method':'collar_minus_depth','raw_text':None,'inferred':True}]
        wells.append(well)
        issues.append({'id':wid+'-review','severity':'warning','code':'BASELINE_REVIEW_REQUIRED',
                       'message':'Автоматические подписи, маркеры и интервалы требуют проверки',
                       'target_id':wid})
    # One physical number caption cannot confirm two boreholes. Prefer the
    # axis with complete markers/depth and proximity to that caption.
    removed=set();caption_groups=[]
    for well in wells:
        box=well['number']['evidence'][0]['bbox']
        cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
        group=next((g for g in caption_groups if g[0]['number']['value']==well['number']['value']
            and abs((g[0]['number']['evidence'][0]['bbox'][0]+g[0]['number']['evidence'][0]['bbox'][2])/2-cx)<45
            and abs((g[0]['number']['evidence'][0]['bbox'][1]+g[0]['number']['evidence'][0]['bbox'][3])/2-cy)<35),None)
        if group is None:caption_groups.append([well])
        else:group.append(well)
    for group in caption_groups:
        if len(group)<2:continue
        def rank(well):
            diag=next(d for d in diagnostics if d.get('refined_axis')==well['axis'])
            box=well['number']['evidence'][0]['bbox'];cx=(box[0]+box[2])/2
            return (int(diag.get('collar_marker') is not None)+int(diag.get('bottom_marker') is not None),
                int(well['total_depth_m']['value'] is not None),-abs(well['axis'][0][0]-cx))
        chosen=max(group,key=rank)
        for well in group:
            if well is chosen:continue
            removed.add(well['id'])
            diag=next(d for d in diagnostics if d.get('refined_axis')==well['axis'])
            diag.update(accepted=False,rejection_reason='duplicate_physical_caption',kept_well_id=chosen['id'])
        issues.append({'id':chosen['id']+'-duplicate-caption','severity':'warning','code':'DUPLICATE_AXIS_MERGED',
            'message':'Несколько геометрических кандидатов относятся к одной подписи; оставлен лучше подтверждённый ствол',
            'target_id':chosen['id']})
    if removed:
        wells=[w for w in wells if w['id'] not in removed]
        anchors=[a for a in anchors if a['well_id'] not in removed]
        issues=[i for i in issues if i['target_id'] not in removed]
    for well in wells:
        wid=well['id'];x,top=well['axis'][0];bottom=well['axis'][-1][1]
        collar=well['collar_elevation_m']['value'];depth=well['total_depth_m']['value']
        diagnostic=next(c for c in diagnostics if c.get('refined_axis')==well['axis'])
        water_record,water_depth,water_records=read_water(engine,rgb,x,top,bottom,depth,
            profile_axes=[w['axis'] for w in wells],owner_axis=well['axis'])
        diagnostic['water_records']=water_records;diagnostic['water_depth']=water_depth
        well['water_depth_m']=make_field(wid+'-water-depth',water_depth,water_record)
        if water_record:
            well['water_depth_m']['evidence'][0]['method']='rapidocr_blue_owned_window'
            well['water_elevation_m']=make_field(wid+'-water-elevation',collar-water_depth,editable=False)
            well['water_elevation_m']['evidence']=[{'image_id':'image-1','bbox':None,'point':None,
                'method':'collar_minus_water_depth','raw_text':None,'inferred':True}]
    calibration=fit_calibration(anchors)
    public_calibration={'profile_id':'profile-1','status':'missing','vertical_offset_m':None,
                'vertical_m_per_px':None,'horizontal_m_per_px':None,'anchors':[]}
    if calibration:
        public_calibration.update(status='needs_review',vertical_offset_m=calibration['offset_m'],
            vertical_m_per_px=calibration['meters_per_pixel'],
            anchors=[{'point_px':a['point_px'],'elevation_m':a['elevation_m']}
                     for a,keep in zip(anchors,calibration['inlier_mask']) if keep])
        for i,(anchor,inside) in enumerate(zip(anchors,calibration['inlier_mask'])):
            if not inside:
                issues.append({'id':f'anchor-outlier-{i}','severity':'warning','code':'CALIBRATION_ANCHOR_OUTLIER',
                    'message':f"Опора {anchor['kind']} исключена: остаток {calibration['residuals_m'][i]:.2f} м",
                    'target_id':anchor['well_id']})
    issues.append({'id':'profile-calibration-review','severity':'warning','code':
        'CALIBRATION_REVIEW_REQUIRED' if calibration else 'CALIBRATION_MISSING',
        'message':'Проверьте автоматические опоры масштаба' if calibration else 'Недостаточно согласованных опор масштаба',
        'target_id':'profile-1'})
    grid_records=read_window(engine,rgb,[0,roi[1],min(rgb.shape[1],roi[0]+180),roi[3]])
    reference_lines=find_reference_lines(rgb,roi,grid_records)
    color_grades={'red':None,'green':None}
    if catalog:
        color_grades.update(catalog.get('ore_colors',{}))
    ore_zones=detect_ore_zones(rgb,roi,color_grades)
    ruler_key=('ruler',id(rgb),tuple(ruler_panel_bbox or [0,0,rgb.shape[1],rgb.shape[0]]))
    if document_cache is not None and ruler_key in document_cache:
        ruler_windows,ruler_records,horizontal,horizontal_diagnostics=document_cache[ruler_key]
    else:
        ruler_windows=propose_ruler_windows(rgb,ruler_panel_bbox)
        ruler_records=[]
        for window in ruler_windows:ruler_records.extend(read_window(engine,rgb,window['bbox']))
        horizontal,horizontal_diagnostics=infer_horizontal_scale(rgb,ruler_records)
        if document_cache is not None:
            document_cache[ruler_key]=(ruler_windows,ruler_records,horizontal,horizontal_diagnostics)
    local_coordinates=apply_local_positions(wells,public_calibration,horizontal)
    if local_coordinates:
        issues.append({'id':'local-profile-coordinates','severity':'warning','code':'LOCAL_PROFILE_COORDINATES',
            'message':'Расстояния вдоль профиля отсчитаны от левой скважины по найденной линейке; географическое положение и азимут не определены',
            'target_id':'profile-1'})
    ore_records=[]
    for well in wells:
        wx,wbottom=well['axis'][-1]
        ore_records.extend(read_window(engine,rgb,[wx-350,max(0,wbottom-60),wx+350,min(rgb.shape[0],wbottom+400)]))
    ore_assignments,ore_assignment_diagnostics=assign_ore_labels(wells,ore_records)
    if ore_assignment_diagnostics['rejected']:
        issues.append({'id':'ore-label-assignment-review','severity':'warning','code':'ORE_LABEL_ASSIGNMENT_REVIEW',
            'message':'Некоторые рудные подписи отклонены: неоднозначная принадлежность, глубина или чтение; причины сохранены в diagnostics',
            'target_id':'profile-1'})
    profile_chains=[]
    if contact_method in ('profile','profile_dotted','profile_dashed'):
        profile_chains,profile_stats=find_profile_chains(rgb,roi,wells,{'candidates':diagnostics+[
            {'kind':'calibration','reference_lines':reference_lines}]})
        diagnostics.append({'kind':'profile_contacts','stats':profile_stats,'chains':profile_chains})
    dotted_chains=[]
    if contact_method in ('profile_dotted','profile_dashed'):
        dotted_chains,dotted_stats=find_dotted_chains(rgb,roi,wells,{'candidates':diagnostics})
        diagnostics.append({'kind':'dotted_contacts','stats':dotted_stats,'chains':dotted_chains})
    dash_chains=[]
    if contact_method=='profile_dashed':
        dash_chains,dash_stats=find_dash_chains(rgb,roi,wells,{'candidates':diagnostics})
        diagnostics.append({'kind':'dashed_contacts','stats':dash_stats,'chains':dash_chains})
    for well in wells:
        diagnostic=next(c for c in diagnostics if c.get('accepted') and c.get('refined_axis')==well['axis'])
        exclusions=[r['bbox'] for r in diagnostic['headers']+diagnostic['footers']+diagnostic.get('water_records',[])]
        detector={'profile_dashed':find_contacts_traced,'profile_dotted':find_contacts_traced,'profile':find_contacts_traced,'traced':find_contacts_traced,'hybrid':find_contacts_hybrid,'lsd':find_contacts_lsd,'hough':find_contacts}[contact_method]
        rejected=[]
        contacts=detector(rgb,well['axis'],roi,exclusions,rejected=rejected)
        if contact_method in ('profile','profile_dotted','profile_dashed'):
            contacts=merge_profile_contacts(rgb,contacts,intersect_profile_chains(well,profile_chains),rejected)
        if contact_method in ('profile_dotted','profile_dashed'):
            contacts=merge_profile_contacts(rgb,contacts,intersect_dotted_chains(well['axis'],dotted_chains),rejected)
        if contact_method=='profile_dashed':
            contacts=merge_profile_contacts(rgb,contacts,intersect_dash_chains(well['axis'],dash_chains),rejected)
        for contact in contacts:
            contact['reference_line']=any(abs(contact['point_px'][1]-line['y_px'])<=4 for line in reference_lines)
        filter_colored_contacts(rgb,contacts,rejected)
        attach_boundary_paths(contacts, profile_chains+dotted_chains+dash_chains)
        if refine_boundaries:
            refine_contact_selection(rgb, contacts, rejected)
            filter_colored_contacts(rgb, contacts, rejected)
        # Selection failures belong to the reject log too: a detected stroke
        # dropped by a threshold must be attributable, not silent.
        for contact in contacts:
            if contact['reference_line']:
                rejected.append({'reason':'reference_line','detector':contact.get('detector') or contact.get('method'),
                    'point_px':contact['point_px']})
            elif not contact_is_selected(contact) and not contact.get('color_rejected'):
                rejected.append({'reason':'solid_fraction','detector':contact.get('detector') or contact.get('method'),
                    'point_px':contact['point_px'],'solid_fraction':contact.get('solid_fraction'),
                    'limit':0.9})
        diagnostic['rejected_contacts']=rejected
        complete=diagnostic.get('collar_marker') is not None and diagnostic.get('bottom_marker') is not None
        well['layers']=build_layers(well,[c for c in contacts if not c['reference_line']],public_calibration,complete)
        well['layers_status']='partial'
        if merge_strokes and well['layers']:
            # Freeze membership after the builder's spacing gate. Rejected and
            # skipped detections cannot reappear when two strokes are merged.
            used=[next(c for c in contacts if np.allclose(c['point_px'], layer['bottom_point_px'], rtol=0, atol=1e-5))
                  for layer in well['layers'][:-1]]
            diagnostic['original_contacts_before_duplicate_merge']=contacts
            contacts,diagnostic['duplicate_stroke_actions']=merge_observed_strokes(rgb,used,well['axis'],roi)
            well['layers']=build_layers(well,contacts,public_calibration,complete)
            if len(well['layers'])!=len(contacts)+1:
                raise ValueError('Duplicate stroke merge lost a retained contact')
        for contact in contacts:
            contact['used_for_layers']=any(np.allclose(contact['point_px'], layer['bottom_point_px'], rtol=0, atol=1e-5)
                                          for layer in well['layers'][:-1])
        diagnostic['contacts']=contacts
        diagnostic['layers']=[]
        if not complete:
            issues.append({'id':well['id']+'-unbounded-layers','severity':'warning','code':'LAYERS_UNBOUNDED',
                'message':'Не удалось ограничить слои маркерами устья и забоя','target_id':well['id']})
        for layer in well['layers']:
            patches=sample_layer_patches(rgb,well,layer,contacts,roi,adaptive=adaptive_patches)
            report=(layer_classifier or classify_layer)(rgb,well,layer,patches,catalog) if catalog else []
            diagnostic['layers'].append({'id':layer['id'],'patches':[{
                'side':p.get('key',p['side']),'bbox':p['bbox'],'valid_fraction':p['valid_fraction']} for p in patches],
                'classification':report})
        issues.append({'id':well['id']+'-layer-review','severity':'warning','code':'LAYER_CANDIDATES_REVIEW_REQUIRED',
            'message':'Контакты являются геометрическими кандидатами; состав и полнота слоёв требуют проверки',
            'target_id':well['id']})
        if not catalog:
            issues.append({'id':well['id']+'-legend-missing','severity':'warning','code':'LEGEND_REQUIRED',
                'message':'Литология и классы руды не определялись: каталог легенды не выбран','target_id':well['id']})
        labels=ore_assignments[well['id']]
        diagnostic['ore_labels']=[{'record':record,**label} for record,label in labels]
        diagnostic['ore_label']=diagnostic['ore_labels'][0] if labels else None
        if labels:
            well['ore_intervals']=[build_ore_label_interval(well,label,record,public_calibration,i)
                for i,(record,label) in enumerate(labels,1)]
            well['ore_status']='partial'
            issues.append({'id':well['id']+'-ore-review','severity':'warning','code':'ORE_LABEL_REVIEW_REQUIRED',
                'message':'Рудный интервал взят из подписанной 5-параметровой подписи; класс выведен из содержания по бортовому 0.01% и требует подтверждения легендой',
                'target_id':well['id']})
        else:
            well['ore_intervals']=build_ore_intervals(well,ore_zones,public_calibration) if complete else []
            well['ore_status']='partial'
            issues.append({'id':well['id']+'-ore-review','severity':'warning','code':'ORE_CONTOURS_REVIEW_REQUIRED',
                'message':'Найдены только геометрические кандидаты замкнутых цветных контуров; подтвердите руду и её класс по легенде. Пустой список не доказывает отсутствие руды',
                'target_id':well['id']})
    diagnostics.append({'kind':'ore','zones':ore_zones,'legend_id':legend_id,'label_assignment':ore_assignment_diagnostics})
    diagnostics.append({'kind':'calibration','anchors':anchors,'fit':calibration,'reference_lines':reference_lines,'grid_records':grid_records,
        'contact_method':contact_method,'horizontal':horizontal,'horizontal_diagnostics':horizontal_diagnostics,
        'ruler_records':ruler_records,'ruler_windows':ruler_windows,'local_coordinates':local_coordinates,
        'caption_axes':caption_diagnostics})
    if seed_rejections:
        diagnostics.append({'kind':'axis_seed_filter','rejected':seed_rejections,
                            'tolerance_px':tolerance,'seeds':list(axis_seeds)})
    result={'schema_version':'1.0.0','id':'result-1','project_id':'project-1','revision':1,
            'view':'automatic','calculation_status':'ready','created_at':datetime.now(timezone.utc).isoformat(),
            'profiles':[{'id':'profile-1','image_id':'image-1','name':'Разрез','roi_bbox':roi}],
            'calibrations':[public_calibration],
            'wells':wells,'issues':issues}
    return result,diagnostics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    selection=parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--roi',type=int,nargs=4)
    selection.add_argument('--auto-profiles',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ocr-config',type=Path,required=True)
    parser.add_argument('--catalog',type=Path)
    parser.add_argument('--legend-id')
    parser.add_argument('--save-patches',action='store_true')
    parser.add_argument('--contact-method',choices=('profile_dashed','profile_dotted','profile','traced','hybrid','lsd','hough'),default='hybrid')
    args=parser.parse_args()
    # Explicit config must refer to locally installed model files; no downloading.
    from rapidocr_onnxruntime import RapidOCR
    with Image.open(args.image) as image:
        rgb=np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
    h,w=rgb.shape[:2]
    if args.roi:
        x0,y0,x1,y1=args.roi
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):
            parser.error('ROI must be nonempty and inside the canonical raster')
    start=time.perf_counter()
    engine=RapidOCR(config_path=str(args.ocr_config))
    catalog=load_catalog(args.catalog) if args.catalog else None
    if bool(args.catalog)!=bool(args.legend_id):
        parser.error('--catalog and --legend-id must be supplied together')
    if args.auto_profiles:
        from .profiles import extract_document
        result,diagnostics=extract_document(rgb,engine,catalog=catalog,legend_id=args.legend_id,contact_method=args.contact_method)
    else:
        result,diagnostics=extract(rgb,args.roi,engine,catalog=catalog,legend_id=args.legend_id,contact_method=args.contact_method)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('result',result),('diagnostics',{'candidates':diagnostics,'elapsed_seconds':time.perf_counter()-start,
        'parameters':{'roi':args.roi,'auto_profiles':args.auto_profiles,'contact_method':args.contact_method,
            'legend_id':args.legend_id,'catalog_matcher':catalog.get('matcher') if catalog else None},
        'runtime':{'opencv':cv2.__version__,'numpy':np.__version__}})]:
        (args.output/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    if args.save_patches:
        directory=args.output/'patches';directory.mkdir(exist_ok=True)
        manifest=[]
        for well in result['wells']:
            diagnostic=next(c for c in diagnostics if c.get('refined_axis')==well['axis'])
            roi=next(p['roi_bbox'] for p in result['profiles'] if p['id']==well['profile_id'])
            for layer in well['layers']:
                for patch in sample_layer_patches(rgb,well,layer,diagnostic.get('contacts',[]),roi):
                    name=layer['id']+'-'+patch.get('key',patch['side'])
                    Image.fromarray(patch['image_rgb']).save(directory/(name+'.png'))
                    Image.fromarray(patch['valid_mask']).save(directory/(name+'-mask.png'))
                    manifest.append({'layer_id':layer['id'],'side':patch['side'],'bbox':patch['bbox'],
                        'image':name+'.png','mask':name+'-mask.png'})
        (directory/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    preview=rgb.copy()
    for well in result['wells']:
        for i,layer in enumerate(well['layers']):
            x,y=map(round,layer['bottom_point_px'])
            cv2.circle(preview,(x,y),5,(230,50,170),2)
            cv2.putText(preview,str(i+1),(x-35,y),cv2.FONT_HERSHEY_SIMPLEX,.45,(190,30,140),1)
    for c in diagnostics:
        if c.get('kind'):
            continue
        if c.get('refined_axis'):
            (x,top),(_,bottom)=c['refined_axis']
            c={**c,'x':x,'top':top,'bottom':bottom}
        x,top,bottom=round(c['x']),round(c['top']),round(c['bottom'])
        color=(0,170,30) if c['accepted'] else (230,120,0)
        cv2.line(preview,(x,top),(x,bottom),color,4)
        cv2.putText(preview,str(c['number'] or '?'),(x+12,top),cv2.FONT_HERSHEY_SIMPLEX,1,color,2)
        for r in c['headers']+c['footers']:
            xa,ya,xb,yb=map(round,r['bbox']);cv2.rectangle(preview,(xa,ya),(xb,yb),(20,100,230),2)
    image=Image.fromarray(preview);image.thumbnail((2200,1600));image.save(args.output/'overlay.png')
    print(json.dumps({'candidates':sum(not c.get('kind') for c in diagnostics),'accepted_wells':len(result['wells']),
        'fields':[{'number':c['number'],'collar':c['collar'],'depth':c['depth'],'water_depth':c.get('water_depth')} for c in diagnostics if not c.get('kind')],
        'seconds':round(time.perf_counter()-start,2)},ensure_ascii=False))
