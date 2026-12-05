"""Conservative template matching against an explicitly selected local legend.

This is an inference baseline, not a trained classifier. Similarity is not a
probability. Catalog size is not measured recognition coverage.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from .glyphs import prepare_glyphs,classify_glyph_patch


def load_catalog(path):
    path=Path(path)
    data=json.loads(path.read_text())
    if data.get('schema_version')!='1.0.0' or not data.get('legend_id'):
        raise ValueError('Unsupported or unidentified legend catalog')
    scales=data.get('scales',[.6,.8,1.,1.2,1.4])
    if not scales or any(not isinstance(s,(int,float)) or not np.isfinite(s) or not .2<=s<=5 for s in scales):
        raise ValueError('Invalid legend template scales')
    classes=[]
    for item in data['classes']:
        templates=[]
        for filename in item['templates']:
            template=cv2.imread(str(path.parent/filename),cv2.IMREAD_GRAYSCALE)
            if template is None:
                raise ValueError(f'Cannot load legend template: {filename}')
            templates.append(template)
        classes.append({**item,'loaded_templates':templates})
    catalog={**data,'classes':classes}
    return prepare_glyphs(catalog) if data.get('matcher')=='glyph_chamfer' else catalog


def classify_patch(image_bgr,catalog,valid_mask=None):
    if catalog.get('matcher')=='glyph_chamfer':return classify_glyph_patch(image_bgr,catalog,valid_mask)
    height,width=image_bgr.shape[:2]
    valid=np.ones((height,width),bool) if valid_mask is None else valid_mask.astype(bool)
    empty={'status':'unknown','class_id':None,'description':None,'score':0.,
           'alternatives':[],'evidence':[],'warnings':[]}
    if valid.shape!=(height,width) or valid.mean()<.65 or valid.sum()<1200:
        return {**empty,'status':'needs_review','warnings':['insufficient_valid_area']}
    gray=cv2.cvtColor(image_bgr,cv2.COLOR_BGR2GRAY)
    ink=255-gray
    ink[~valid]=0
    if np.count_nonzero((ink>80)&valid)<30:
        return {**empty,'warnings':['insufficient_symbols']}
    ranking=[]
    for item in catalog['classes']:
        matches=[]
        for tid,template in enumerate(item['loaded_templates']):
            for scale in catalog.get('scales',(.6,.8,1.,1.2,1.4)):
                th,tw=template.shape
                w,h=max(3,round(tw*scale)),max(3,round(th*scale))
                if w>width or h>height:
                    continue
                sample=cv2.resize(template,(w,h))
                if np.std(sample)<10:
                    continue
                scores=cv2.matchTemplate(ink,sample,cv2.TM_CCOEFF_NORMED)
                # Coverage is checked separately; hidden pixels must never
                # improve a match simply because they were painted white.
                coverage=cv2.matchTemplate(valid.astype('float32'),np.ones((h,w),np.float32),cv2.TM_CCORR)/(h*w)
                scores[coverage<.95]=-1
                for _ in range(8):
                    _,score,_,location=cv2.minMaxLoc(scores)
                    if not np.isfinite(score) or score<.84:
                        break
                    x,y=location
                    if not any(np.hypot(x+w/2-m['cx'],y+h/2-m['cy'])<max(12,min(w,h)) for m in matches):
                        matches.append({'bbox_xyxy':[x,y,x+w,y+h],'score':float(score),
                            'symbol_id':f"{item['class_id']}-{tid}",'cx':x+w/2,'cy':y+h/2,'template_ink':sample})
                    scores[max(0,y-h//2):min(scores.shape[0],y+h//2+1),
                           max(0,x-w//2):min(scores.shape[1],x+w//2+1)]=-1
        if matches:
            top=sorted(matches,key=lambda m:m['score'],reverse=True)
            # Aggregate non-overlapping motifs and account for unexplained
            # ink. Layer acceptance additionally requires two agreeing patches.
            explained=np.zeros((height,width),dtype=bool)
            for match in top:
                xa,ya,xb,yb=match['bbox_xyxy']
                stencil=(match['template_ink']>60).astype('uint8')
                stencil=cv2.dilate(stencil,np.ones((3,3),np.uint8)).astype(bool)
                explained[ya:yb,xa:xb]|=stencil
            actual=(ink>80)&valid
            coverage=float(np.count_nonzero(explained&actual)/max(1,np.count_nonzero(actual)))
            score=.65*float(np.mean([m['score'] for m in top[:3]]))+.35*coverage
            ranking.append({'class_id':item['class_id'],'description':item['description'],
                            'score':score,'coverage':coverage,'matches':top[:8]})
    ranking.sort(key=lambda r:r['score'],reverse=True)
    if not ranking:
        return {**empty,'warnings':['no_supported_match']}
    best=ranking[0];margin=best['score']-ranking[1]['score'] if len(ranking)>1 else best['score']
    alternatives=[{k:r[k] for k in ('class_id','description','score')} for r in ranking[:3]]
    accepted=best['score']>=.88 and best['coverage']>=.65 and margin>=.045 and len(best['matches'])>=1
    return {'status':'ok' if accepted else 'needs_review',
        'class_id':best['class_id'] if accepted else None,
        'description':best['description'] if accepted else None,
        'score':best['score'],'alternatives':alternatives,
        'evidence':[{k:m[k] for k in ('symbol_id','bbox_xyxy','score')} for m in best['matches']],
        'warnings':[] if accepted else ['ambiguous_or_insufficient_matches']}


def classify_layer(rgb,well,layer,patches,catalog):
    reports=[]
    for patch in patches:
        report=classify_patch(cv2.cvtColor(patch['image_rgb'],cv2.COLOR_RGB2BGR),catalog,patch['valid_mask'])
        reports.append({'bbox':patch['bbox'],'side':patch.get('key',patch['side']),**report})
    accepted=[r for r in reports if r['status']=='ok']
    # Two matching patches are a gate, not independent accuracy evidence.
    if len(accepted)<2 or len({r['class_id'] for r in accepted})!=1:
        return reports
    first=accepted[0]
    evidence=[{'image_id':well['image_id'],'bbox':r['bbox'],'point':None,
        'method':'legend_glyph_chamfer' if catalog.get('matcher')=='glyph_chamfer' else 'legend_motif_matching',
        'raw_text':first['description'],'inferred':True} for r in accepted]
    for field,value in [('lithology_code',first['class_id']),('lithology_description',first['description'])]:
        layer[field].update(value=value,status='needs_review',confidence=None,evidence=evidence)
    return reports
