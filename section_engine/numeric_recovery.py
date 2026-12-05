"""Re-OCR a numeric label contaminated by an adjacent hatch glyph.

Never strip a decoration and accept the remainder without a matching second
recognition from the estimated numeric crop.
"""
import re
import cv2
import numpy as np


def recover_depth_records(engine,rgb,records):
    recovered=[];height,width=rgb.shape[:2]
    for record in records:
        text=record['text'].replace(' ','')
        match=re.fullmatch(r'[Xx×*/\\]*(\d+[.,]\d+)[Xx×*/\\мm]*',text)
        if not match or match[1]==text:continue
        expected=match[1].replace(',','.')
        box=record['bbox'];a,b=match.span(1)
        xa=box[0]+(box[2]-box[0])*a/len(text)
        xb=box[0]+(box[2]-box[0])*b/len(text)
        for margin in (2,6):
            x0,x1=max(0,int(xa-margin)),min(width,int(xb+margin+1))
            y0,y1=max(0,int(box[1]-2)),min(height,int(box[3]+3))
            if x1<=x0 or y1<=y0:continue
            output,_=engine(cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2BGR),use_cls=False)
            confirmed=False
            for points,value,score in output or []:
                if value.replace(' ','').replace(',','.')!=expected:continue
                points=np.asarray(points)+[x0,y0]
                recovered.append({'text':expected,'source_text':record['text'],
                    'score':min(float(score),record.get('score',float(score))),
                    'bbox':[float(points[:,0].min()),float(points[:,1].min()),
                            float(points[:,0].max()),float(points[:,1].max())],
                    'method':'rapidocr_numeric_recrop','source_bbox':record['bbox']})
                confirmed=True;break
            if confirmed:break
    return recovered
