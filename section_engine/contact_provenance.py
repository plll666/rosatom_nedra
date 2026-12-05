"""Reject contacts supported only by a consistently colored source stroke.

This checks the original ink around detector segments, including their width.
It does not classify rock composition or remove a contact by its depth alone.
"""
from __future__ import annotations

import numpy as np

from .layers import contact_is_selected


def measure_segment_color(rgb, segment):
    a,b=np.asarray(segment,dtype=float)
    vector=b-a;length=float(np.linalg.norm(vector))
    if length<1:return None
    count=min(160,max(2,int(length)))
    points=a+np.linspace(0,1,count)[:,None]*vector
    normal=np.array([-vector[1],vector[0]])/length
    samples=points[None,:,:]+np.arange(-3,4)[:,None,None]*normal
    indices=np.rint(samples).astype(int)
    valid=(indices[:,:,0]>=0)&(indices[:,:,0]<rgb.shape[1])&(indices[:,:,1]>=0)&(indices[:,:,1]<rgb.shape[0])
    ix=np.clip(indices[:,:,0],0,rgb.shape[1]-1);iy=np.clip(indices[:,:,1],0,rgb.shape[0]-1)
    pixels=rgb[iy,ix].astype(np.int16)
    brightness=pixels.mean(axis=2);brightness[~valid]=1000
    darkest=np.argmin(brightness,axis=0)
    usable=valid[darkest,np.arange(count)]
    if usable.sum()<30:return None
    pixels=pixels[darkest,np.arange(count)][usable]
    intensity=pixels.mean(axis=1)
    ink=intensity<245
    chroma=np.ptp(pixels,axis=1)
    # A consistent dominant channel distinguishes colored curves from random
    # JPEG fringes. Low saturation alone does not make a stroke neutral.
    ranked=np.sort(pixels,axis=1)
    dominant=(ranked[:,-1]-ranked[:,-2]>=8)&(chroma>12)&ink
    channels=np.argmax(pixels,axis=1)
    color_fraction=max(float(np.mean(dominant&(channels==i))) for i in range(3))
    neutral=(chroma<=12)&(intensity<230)
    return dict(length_px=length,sample_count=int(usable.sum()),
                colored_fraction=color_fraction,neutral_fraction=float(neutral.mean()),
                ink_fraction=float(ink.mean()),median_rgb=np.median(pixels,axis=0).tolist())


def filter_colored_contacts(rgb,contacts,rejected=None):
    """Suppress only long, color-supported contacts lacking neutral evidence."""
    for contact in contacts:
        if not contact_is_selected(contact):continue
        segments=contact.get('segments',[])+contact.get('supporting_segments',[])
        evidence=[];seen=set()
        for source in segments:
            segment=source.get('segment')
            if not segment:continue
            key=tuple(np.asarray(segment).ravel())
            if key in seen:continue
            seen.add(key)
            measurement=measure_segment_color(rgb,segment)
            if measurement is not None:evidence.append(measurement)
        if not evidence:continue
        contact['source_color_evidence']=evidence
        independent_neutral=any(e['length_px']>=60 and e['neutral_fraction']>=.5 for e in evidence)
        colored=any(e['length_px']>=80 and e['colored_fraction']>=.75 and e['neutral_fraction']<.15 for e in evidence)
        if colored and not independent_neutral:
            contact['selected_for_layers']=False
            contact['color_rejected']=True
            if rejected is not None:
                rejected.append(dict(reason='colored_curve_support',point_px=contact['point_px'],
                    detector=contact.get('method'),evidence=evidence))
    return contacts
