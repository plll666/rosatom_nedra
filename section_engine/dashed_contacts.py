"""Oriented dash chains for the experimental profile_dashed mode.

This proposes image-supported contours, without assigning geological meaning.
Only original RGB, ROI, well axes and OCR exclusions are used."""
from __future__ import annotations
import cv2
import numpy as np

PARAMS=dict(gray=230,chroma=25,min_width=10,max_width=65,max_height=35,
 min_area=10,max_area=250,min_anisotropy=12.,max_slope=.8,max_link_dx=110.,
 max_tangent_difference=.23,max_prediction_error=5.,min_count=10,min_span=320.,
 min_observed_fraction=.45,max_pitch_length_ratio=2.1,max_background_ratio=1.8,
 min_side_count=3,side_window=160.,max_axis_gap=105.)

def find_dash_components(rgb,roi,wells,diagnostics):
 x0,y0,x1,y1=map(int,roi);patch=rgb[y0:y1,x0:x1]
 gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
 mask=((gray<PARAMS['gray'])&(np.ptp(patch.astype(np.int16),axis=2)<=PARAMS['chroma'])).astype(np.uint8)
 for well in wells:
  a,b=np.asarray(well['axis'])[[0,-1]];cv2.line(mask,(round(a[0]-x0),round(a[1]-y0)),(round(b[0]-x0),round(b[1]-y0)),0,14)
 for d in diagnostics['candidates']:
  if not d.get('accepted'):continue
  for r in d.get('headers',[])+d.get('footers',[])+d.get('water_records',[]):
   a,b,c,e=r['bbox'];xa,xb=max(0,int(a-x0)-2),min(mask.shape[1],int(c-x0)+3);ya,yb=max(0,int(b-y0)-2),min(mask.shape[0],int(e-y0)+3)
   if xa<xb and ya<yb:mask[ya:yb,xa:xb]=0
 _,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8);items=[]
 for label,((x,y,w,h,area),(cx,cy)) in enumerate(zip(stats[1:],centers[1:]),1):
  if not PARAMS['min_width']<=w<=PARAMS['max_width'] or h>PARAMS['max_height']:continue
  if not PARAMS['min_area']<=area<=PARAMS['max_area']:continue
  yy,xx=np.nonzero(labels[y:y+h,x:x+w]==label);coordinates=np.column_stack([xx,yy]).astype(float)
  cov=np.cov(coordinates.T);values,vectors=np.linalg.eigh(cov);vector=vectors[:,-1]
  if abs(vector[0])<.7:continue
  slope=float(vector[1]/vector[0]);ratio=float(values[-1]/max(values[0],.05))
  if abs(slope)>PARAMS['max_slope'] or ratio<PARAMS['min_anisotropy']:continue
  items.append(dict(point=[float(cx+x0),float(cy+y0)],bbox=[int(x+x0),int(y+y0),int(x+x0+w),int(y+y0+h)],slope=slope,width=int(w),area=int(area),anisotropy=ratio))
 return sorted(items,key=lambda s:s['point'][0])

def build_dash_chains(items):
 if not items:return []
 p=np.asarray([c['point'] for c in items]);slopes=np.array([c['slope'] for c in items]);widths=np.array([c['width'] for c in items]);n=len(p)
 score=widths.astype(float).copy();parent=np.full(n,-1,int);counts=np.ones(n,int)
 for j in range(n):
  lo=np.searchsorted(p[:,0],p[j,0]-PARAMS['max_link_dx']);ids=np.arange(lo,j)
  if not len(ids):continue
  dx=p[j,0]-p[ids,0];dy=p[j,1]-p[ids,1]
  gap=dx-(widths[ids]+widths[j])/2
  turn=np.abs(slopes[ids]-slopes[j]);error=np.abs(dy-(slopes[ids]+slopes[j])*.5*dx)
  good=(gap>=1)&(gap<=60)&(turn<=PARAMS['max_tangent_difference'])&(error<=PARAMS['max_prediction_error'])
  ids=ids[good];gap=gap[good];turn=turn[good];error=error[good]
  if not len(ids):continue
  val=score[ids]+widths[j]-.5*gap-20*turn-error
  k=int(np.argmax(val))
  if val[k]>score[j]:i=int(ids[k]);score[j]=val[k];parent[j]=i;counts[j]=counts[i]+1
 chains=[];seen=set()
 for end in np.argsort(score)[::-1]:
  if counts[end]<PARAMS['min_count']:continue
  ids=[];i=int(end)
  while i>=0:ids.append(i);i=int(parent[i])
  ids=ids[::-1];pts=p[ids];span=float(pts[-1,0]-pts[0,0])
  if span<PARAMS['min_span'] or sum(i in seen for i in ids)>.5*len(ids):continue
  observed=float(widths[ids].sum()/span);pitch=float(np.median(np.diff(pts[:,0])));median_width=float(np.median(widths[ids]))
  if observed<PARAMS['min_observed_fraction'] or pitch/median_width>PARAMS['max_pitch_length_ratio']:continue
  neighbours=p[(p[:,0]>=pts[0,0])&(p[:,0]<=pts[-1,0])];distance=np.abs(neighbours[:,1]-np.interp(neighbours[:,0],pts[:,0],pts[:,1]))
  background=float(np.count_nonzero((distance>5)&(distance<65))/len(ids))
  if background>=PARAMS['max_background_ratio']:continue
  chains.append(dict(id=f'dashed-{len(chains)+1}',points_px=pts.tolist(),components=[items[i] for i in ids],
   count=len(ids),span_px=span,observed_fraction=min(1.,observed),median_pitch_px=pitch,background_ratio=background))
  seen.update(ids)
 return chains

def intersect_dash_chains(axis,chains):
 from section_engine.boundary_paths import path_axis_intersection
 contacts=[]
 for ch in chains:
  point=path_axis_intersection(ch['points_px'],axis)
  if point is None or not axis[0][1]+12<point[1]<axis[-1][1]-12:continue
  pts=np.asarray(ch['points_px']);x,y=point
  left=pts[(pts[:,0]<x-8)&(pts[:,0]>x-PARAMS['side_window'])];right=pts[(pts[:,0]>x+8)&(pts[:,0]<x+PARAMS['side_window'])]
  if min(len(left),len(right))<PARAMS['min_side_count']:continue
  if right[0,0]-left[-1,0]>PARAMS['max_axis_gap']:continue
  evidence=[]
  for side,part in [('L',left),('R',right)]:
   slope,offset=np.polyfit(part[:,0]-x,part[:,1],1);residual=np.percentile(np.abs(part[:,1]-(slope*(part[:,0]-x)+offset)),90)
   if residual>4:break
   evidence.append(dict(segment=[part[0].tolist(),part[-1].tolist()],slope=float(slope),side=side,length_px=float(np.linalg.norm(part[-1]-part[0]))))
  if len(evidence)!=2:continue
  contacts.append(dict(point_px=point,selected_for_layers=True,requires_review=True,support='bilateral',method='oriented_dash_components',chain_id=ch['id'],segments=evidence,dashed_evidence=dict(count=ch['count'],median_pitch_px=ch['median_pitch_px'],observed_centers_px=ch['points_px'])))
 return contacts

def find_dash_chains(rgb,roi,wells,diagnostics):
 items=find_dash_components(rgb,roi,wells,diagnostics);chains=build_dash_chains(items)
 return chains,dict(component_count=len(items),chain_count=len(chains))
