"""Cut a catalog from a supplied, human-transcribed legend index.

Input: legend image plus JSON {legend_id, source, classes:[{class_id,
description,bbox_xyxy}]}. Coordinates are original pixels. No labels are guessed.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legend',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    index=json.loads(args.index.read_text())
    with Image.open(args.legend) as im:
        rgb=np.array(im.convert('RGB'))
    args.output.mkdir(parents=True,exist_ok=True)
    classes=[]
    for item in index['classes']:
        x0,y0,x1,y1=item['bbox_xyxy']
        if not (0<=x0<x1<=rgb.shape[1] and 0<=y0<y1<=rgb.shape[0]):
            raise ValueError(f"Invalid legend box: {item['class_id']}")
        gray=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY)
        ink=255-gray
        if index.get('matcher')=='glyph_chamfer':
            # A composite legend cell needs every motif type. Keeping only
            # three large components can silently discard dots/triangles and
            # make a mixed texture indistinguishable from a simpler one.
            filename=f"{item['class_id']}-pattern.png"
            if not cv2.imwrite(str(args.output/filename),ink):raise OSError(filename)
            classes.append({'class_id':item['class_id'],'description':item['description'],
                'legend_bbox_xyxy':item['bbox_xyxy'],'templates':[filename],'notes':item.get('notes','')})
            continue
        binary=(ink>75).astype('uint8')*255
        grouped=cv2.dilate(binary,np.ones((7,7),np.uint8))
        _,labels,stats,_=cv2.connectedComponentsWithStats(grouped)
        motifs=[]
        for label,(x,y,w,h,area) in enumerate(stats[1:],1):
            if area<12 or w<4 or h<4 or area/(w*h)>.9:
                continue
            if x==0 or y==0 or x+w>=ink.shape[1] or y+h>=ink.shape[0]:
                continue
            motifs.append((int(area),int(x),int(y),int(w),int(h),label))
        # Keep up to three distinct shapes. Isolated dots need a larger
        # pattern rather than a trivially matching filled square template.
        filenames=[]
        for n,(_,x,y,w,h,label) in enumerate(sorted(motifs,reverse=True)[:3]):
            sample=ink[max(0,y-3):y+h+3,max(0,x-3):x+w+3]
            filename=f"{item['class_id']}-{n}.png"
            if not cv2.imwrite(str(args.output/filename),sample):raise OSError(filename)
            filenames.append(filename)
        if not filenames:
            # Full texture sample; no claim that every indexed class works.
            filename=f"{item['class_id']}-texture.png"
            cv2.imwrite(str(args.output/filename),ink)
            filenames=[filename]
        classes.append({'class_id':item['class_id'],'description':item['description'],
            'legend_bbox_xyxy':item['bbox_xyxy'],'templates':filenames,'notes':item.get('notes','')})
    data={'schema_version':'1.0.0','legend_id':index['legend_id'],'source':index['source'],
          'ore_colors':index.get('ore_colors',{}),'classes':classes,
          'limitations':'Human-transcribed catalog; number of classes is not measured recognition coverage.'}
    if 'scales' in index:data['scales']=index['scales']
    if 'matcher' in index:data['matcher']=index['matcher']
    (args.output/'catalog.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
