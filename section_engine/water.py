"""Color-supported OCR of groundwater labels near a borehole."""
from __future__ import annotations

import re
import cv2
import numpy as np


def read_water(engine, rgb, axis_x, collar_y, bottom_y, total_depth,*,profile_axes=None,owner_axis=None):
    height,width=rgb.shape[:2]
    x0,x1=max(0,round(axis_x-205)),min(width,round(axis_x+205))
    y0,y1=max(0,round(collar_y-110)),min(height,round(bottom_y+30))
    if y1<=y0 or x1<=x0:
        return None,None,[]
    patch=rgb[y0:y1,x0:x1]
    v=patch.astype(np.int16)
    mask=((v[:,:,2]>v[:,:,0]+25)&(v[:,:,2]>v[:,:,1]+10)).astype('uint8')*255
    if np.count_nonzero(mask)<10:
        return None,None,[]
    # Suppress the continuous water curve, retaining detached blue glyphs.
    lines=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((1,45),np.uint8))
    ink=cv2.subtract(mask,lines)
    image=cv2.cvtColor(255-ink,cv2.COLOR_GRAY2BGR)
    output,_=engine(image,use_cls=False)
    records=[];options=[]
    for points,text,score in output or []:
        points=np.asarray(points)+[x0,y0]
        bbox=[float(points[:,0].min()),float(points[:,1].min()),
              float(points[:,0].max()),float(points[:,1].max())]
        record={'text':text,'score':float(score),'bbox':bbox}
        records.append(record)
        normalized=text.replace(' ','').replace(',','.')
        if not re.fullmatch(r'\d+\.\d+',normalized):
            continue
        value=float(normalized);cx=(bbox[0]+bbox[2])/2
        if not (axis_x-200 <= cx <= axis_x+200):
            continue
        if total_depth is not None and value>total_depth:
            continue
        if profile_axes and owner_axis is not None:
            cy=(bbox[1]+bbox[3])/2;owners=[]
            for axis in profile_axes:
                (xt,yt),(xb,yb)=axis[0],axis[-1]
                if yb<=yt or not yt-110<=cy<=yb+30:continue
                px=xt+(xb-xt)*(cy-yt)/(yb-yt)
                owners.append((abs(cx-px),axis))
            owners.sort(key=lambda item:item[0])
            if not owners or owners[0][1]!=owner_axis:
                record['ownership']='other_well';continue
            if len(owners)>1 and owners[1][0]-owners[0][0]<25:
                record['ownership']='ambiguous';continue
            record['ownership']='owner_well'
        options.append((abs(cx-axis_x),record,value))
    if not options:
        return None,None,records
    # Do not choose silently between multiple distinct plausible observations.
    if len({item[2] for item in options})>1:
        return None,None,records
    _,record,value=min(options,key=lambda item:item[0])
    return record,value,records
