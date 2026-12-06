"""Image-only continuation check, applied after confirmed dashed recovery."""
from argparse import ArgumentParser
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from section_engine.contact_continuation import filter_unsupported_extrapolations,PARAMETERS
from section_engine.layers import build_layers,contact_is_selected
from .boundaries_refine import write


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fixtures',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True,help='Saved output of boundaries_refine')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    for case in ['organizer','dataset']:
        start=time.perf_counter();previous=a.previous/case
        baseline=json.loads((previous/'result.json').read_text());diagnostics=json.loads((previous/'diagnostics.json').read_text())
        result=deepcopy(baseline)
        with Image.open(a.fixtures/'data'/case/'section.jpg') as im:rgb=np.asarray(im.convert('RGB'))
        actions=[];changed=[]
        for well in result['wells']:
            detail=next(d for d in diagnostics if d.get('refined_axis')==well['axis'] and d.get('profile_id',well['profile_id'])==well['profile_id'])
            roi=next(p['roi_bbox'] for p in result['profiles'] if p['id']==well['profile_id'])
            boxes=[r['bbox'] for key in ['headers','footers','water_records'] for r in detail.get(key,[])]
            contacts=detail['contacts']
            decisions=filter_unsupported_extrapolations(rgb,well,contacts,result['wells'],roi,boxes,detail.setdefault('rejected_contacts',[]))
            actions.extend(dict(well=well['number']['value'],**d) for d in decisions)
            if decisions:
                calibration=next(c for c in result['calibrations'] if c['profile_id']==well['profile_id'])
                complete=detail.get('collar_marker') is not None and detail.get('bottom_marker') is not None
                well['layers']=build_layers(well,contacts,calibration,complete);changed.append(well['id'])
            used={tuple(l['bottom_point_px']) for l in well['layers'][:-1]}
            for c in contacts:c['used_for_layers']=tuple(c['point_px']) in used and contact_is_selected(c)
        assert [w['axis'] for w in result['wells']]==[w['axis'] for w in baseline['wells']]
        assert result['calibrations']==baseline['calibrations']
        out=a.output/case;write(out/'baseline.json',baseline);write(out/'result.json',result);write(out/'diagnostics.json',diagnostics)
        write(out/'summary.json',dict(actions=actions,changed_wells=changed,parameters=PARAMETERS,
            before_intervals=sum(len(w['layers']) for w in baseline['wells']),after_intervals=sum(len(w['layers']) for w in result['wells']),
            axes_and_calibration_unchanged=True,seconds=time.perf_counter()-start,
            source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [previous/'result.json',previous/'diagnostics.json',a.fixtures/'data'/case/'section.jpg']},
            inference_inputs='Image and saved automatic contacts/axes/calibration; no reference labels; no OCR/DINO replay'))
        print(case,'rejected',[(action['well'],round(action['point_px'][1],2)) for action in actions],flush=True)


if __name__=='__main__':main()
