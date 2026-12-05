"""Scale-normalized glyph comparison against an explicit legend (chamfer)."""
import cv2
import numpy as np


def components(ink,valid=None):
    binary=(ink>22).astype(np.uint8)
    clearance=None
    if valid is not None:
        binary[~valid.astype(bool)]=0
        clearance=cv2.distanceTransform(valid.astype(np.uint8),cv2.DIST_L2,3)
    grouped=cv2.dilate(binary,np.ones((3,3),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(grouped)
    output=[]
    for x,y,w,h,area in stats[1:]:
        if w<3 or h<3 or w>100 or h>100 or area<12 or x==0 or y==0 or x+w>=binary.shape[1] or y+h>=binary.shape[0]:continue
        sample=binary[y:y+h,x:x+w];count=int(sample.sum())
        if count<7:continue
        # A glyph cut by a water/curve mask is an incomplete observation,
        # not a new symbol such as a dash or a vertical stroke.
        if clearance is not None and float(clearance[y:y+h,x:x+w][sample>0].min())<1.5:continue
        factor=40/max(w,h);nw,nh=max(2,round(w*factor)),max(2,round(h*factor))
        normalized=np.zeros((48,48),np.uint8)
        normalized[(48-nh)//2:(48-nh)//2+nh,(48-nw)//2:(48-nw)//2+nw]=cv2.resize(sample,(nw,nh),interpolation=cv2.INTER_NEAREST)
        output.append({'mask':normalized.astype(bool),'distance':cv2.distanceTransform(1-normalized,cv2.DIST_L2,3),
            'area':count,'bbox':[int(x),int(y),int(x+w),int(y+h)]})
    return output


def glyph_distance(a,b):
    return (float(a['distance'][b['mask']].mean())+float(b['distance'][a['mask']].mean()))/96


def prepare_glyphs(catalog):
    for item in catalog['classes']:
        glyphs=[]
        for template in item['loaded_templates']:
            for glyph in components(np.pad(template,5)):
                if not any(glyph_distance(glyph,other)<.02 for other in glyphs):glyphs.append(glyph)
        item['loaded_glyphs']=glyphs
    return catalog


def classify_glyph_patch(image_bgr,catalog,valid_mask=None):
    h,w=image_bgr.shape[:2]
    empty={'status':'unknown','class_id':None,'description':None,'score':0.,'alternatives':[],'evidence':[],'warnings':[]}
    valid=np.ones((h,w),bool) if valid_mask is None else valid_mask.astype(bool)
    if valid.shape!=(h,w) or valid.mean()<.65 or valid.sum()<1200:
        return {**empty,'status':'needs_review','warnings':['insufficient_valid_area']}
    ink=255-cv2.cvtColor(image_bgr,cv2.COLOR_BGR2GRAY)
    ink[np.ptp(image_bgr.astype(np.int16),axis=2)>65]=0
    query=components(ink,valid)
    if not query:return {**empty,'warnings':['no_complete_glyphs']}
    ranking=[]
    for item in catalog['classes']:
        glyphs=item['loaded_glyphs']
        if not glyphs:continue
        distances=np.asarray([[glyph_distance(q,g) for g in glyphs] for q in query])
        minima=distances.min(axis=1);matched=minima<.05
        coverage=sum(q['area'] for q,m in zip(query,matched) if m)/sum(q['area'] for q in query)
        completeness=float(np.mean(distances.min(axis=0)<.05))
        score=(.65*coverage+.35*float(np.exp(-np.mean(np.minimum(minima,.2))/.07)))*completeness
        ranking.append({'class_id':item['class_id'],'description':item['description'],'score':score,
            'coverage':coverage,'completeness':completeness,
            'evidence':[{'symbol_id':item['class_id'],'bbox_xyxy':q['bbox'],'score':float(1/(1+d))}
                for q,m,d in zip(query,matched,minima) if m]})
    ranking.sort(key=lambda r:-r['score'])
    if not ranking:return empty
    first=ranking[0];margin=first['score']-(ranking[1]['score'] if len(ranking)>1 else 0)
    accepted=first['score']>=.9 and first['coverage']>=.85 and first['completeness']==1 and margin>=.12
    return {'status':'ok' if accepted else 'needs_review','class_id':first['class_id'] if accepted else None,
        'description':first['description'] if accepted else None,'score':first['score'],
        'alternatives':[{k:r[k] for k in ('class_id','description','score')} for r in ranking[:3]],
        'evidence':first['evidence'],'warnings':[] if accepted else ['ambiguous_glyph_distribution']}
