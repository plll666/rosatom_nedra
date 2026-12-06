"""Recover shafts from paired well-number/collar captions in a profile header."""
import re
import numpy as np


def pair_header_records(records):
    pairs=[]
    for record in records:
        identifier=record['text'].replace(' ','')
        if not re.fullmatch(r'\d{1,6}[A-Za-zА-Яа-я]?',identifier):continue
        box=record['bbox'];cx=(box[0]+box[2])/2
        below=[]
        for other in records:
            text=other['text'].replace(' ','').replace(',','.')
            if not re.fullmatch(r'-?\d+\.\d+',text):continue
            ob=other['bbox'];dx=abs((ob[0]+ob[2])/2-cx);dy=ob[1]-box[3]
            if dx<=55 and -5<=dy<=55:below.append((dx+max(0,dy),other,float(text)))
        if not below:continue
        _,collar,value=min(below,key=lambda item:item[0])
        if any(abs(cx-p['x'])<45 and abs(box[1]-p['id_record']['bbox'][1])<35 for p in pairs):continue
        pairs.append({'x':float(cx),'id_record':record,'collar_record':collar,'collar':value})
    return pairs


def select_header_pair(records, axis_x, endpoint, *, max_number_y=None):
    """Confirm a spatial pair instead of combining unrelated numeric columns."""
    limit = endpoint + 25 if max_number_y is None else max_number_y
    pairs = [pair for pair in pair_header_records(records)
             if abs(pair['x'] - axis_x) < 160
             and (pair['id_record']['bbox'][1] + pair['id_record']['bbox'][3]) / 2 <= limit]
    if not pairs:
        return None
    return min(pairs, key=lambda pair: abs(pair['x'] - axis_x) + .3 * abs(
        (pair['id_record']['bbox'][1] + pair['id_record']['bbox'][3]) / 2 - endpoint))


def augment_axes_from_captions(rgb,roi,engine,candidates):
    from .pipeline import read_window,find_axes
    x0,y0,x1,y1=roi
    top=max(0,y0-200);bottom=min(rgb.shape[0],y0+min(700,int((y1-y0)*.4)))
    records=[]
    for x in range(x0,x1,1000):
        records.extend(read_window(engine,rgb,[max(x0,x-80),top,min(x1,x+1120),bottom]))
    pairs=pair_header_records(records)
    rejected=[]
    if len(pairs)>=3:
        median=float(np.median([p['collar'] for p in pairs]));limit=max(100.,abs(median)*.25)
        rejected=[{'pair':p,'reason':'collar_outside_header_consensus'} for p in pairs if abs(p['collar']-median)>limit]
        pairs=[p for p in pairs if abs(p['collar']-median)<=limit]
    updated=[dict(c) for c in candidates]
    for pair in sorted(pairs,key=lambda p:p['id_record']['bbox'][1]):
        cx=pair['x'];label_bottom=pair['collar_record']['bbox'][3]
        close=[c for c in updated if abs(c['x']-cx)<120 and c['top']>=pair['id_record']['bbox'][1]-80]
        if close:
            chosen=min(close,key=lambda c:abs(c['x']-cx))
        else:
            local=[max(x0,int(cx-110)),max(y0,int(label_bottom-10)),min(x1,int(cx+110)),y1]
            if local[2]-local[0]<80 or local[3]-local[1]<80:continue
            found=find_axes(rgb,local)
            found=[c for c in found if abs(c['x']-cx)<120 and label_bottom-15<=c['top']<=label_bottom+180]
            if not found:
                rejected.append({'pair':pair,'reason':'caption_without_shaft'});continue
            chosen=min(found,key=lambda c:abs(c['x']-cx)+.15*abs(c['top']-label_bottom))
            chosen['source']='caption_confirmed_local_shaft';updated.append(chosen)
        if 'caption_records' in chosen:continue
        chosen['caption_records']=[pair['id_record'],pair['collar_record']]
    return sorted(updated,key=lambda c:c['x']),{'pairs':pairs,'rejected':rejected,'records':records}
