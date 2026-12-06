"""Compare shared raster evidence without OCR, DINO or expert labels."""
from argparse import ArgumentParser
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from section_engine.contact_duplicates import suppress_redundant_contacts,PARAMETERS
from section_engine.layers import build_layers,contact_is_selected
from .boundaries_refine import write


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    for case in ['organizer','dataset']:
        started=time.perf_counter();run=a.previous/case
        baseline=json.loads((run/'result.json').read_text());details=json.loads((run/'diagnostics.json').read_text())
        result=deepcopy(baseline)
        with Image.open(a.fixtures/'data'/case/'section.jpg') as im:rgb=np.asarray(im.convert('RGB'))
        actions=[]
        for well in result['wells']:
            detail=next(d for d in details if d.get('refined_axis')==well['axis'] and d.get('profile_id',well['profile_id'])==well['profile_id'])
            boxes=[r['bbox'] for key in ['headers','footers','water_records'] for r in detail.get(key,[])]
            contacts=detail['contacts']
            changes=suppress_redundant_contacts(rgb,contacts,result['wells'],boxes,detail.setdefault('rejected_contacts',[]))
            actions.extend(dict(well=well['number']['value'],**c) for c in changes)
            if changes:
                calibration=next(c for c in result['calibrations'] if c['profile_id']==well['profile_id'])
                complete=detail.get('collar_marker') is not None and detail.get('bottom_marker') is not None
                well['layers']=build_layers(well,contacts,calibration,complete)
            used={tuple(l['bottom_point_px']) for l in well['layers'][:-1]}
            for c in contacts:c['used_for_layers']=tuple(c['point_px']) in used and contact_is_selected(c)
        assert result['calibrations']==baseline['calibrations']
        assert [w['axis'] for w in result['wells']]==[w['axis'] for w in baseline['wells']]
        oldpoints={(w['id'],*l['bottom_point_px']) for w in baseline['wells'] for l in w['layers']}
        newpoints={(w['id'],*l['bottom_point_px']) for w in result['wells'] for l in w['layers']}
        assert newpoints<=oldpoints and len(oldpoints-newpoints)==len(actions)
        out=a.output/case;write(out/'baseline.json',baseline);write(out/'result.json',result);write(out/'diagnostics.json',details)
        write(out/'summary.json',dict(actions=actions,parameters=PARAMETERS,
            before_intervals=sum(len(w['layers']) for w in baseline['wells']),after_intervals=sum(len(w['layers']) for w in result['wells']),
            axes_and_calibration_unchanged=True,retained_points_unchanged=True,seconds=time.perf_counter()-started,
            source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [run/'result.json',run/'diagnostics.json',a.fixtures/'data'/case/'section.jpg']},
            inference_inputs='Image and frozen automatic contacts/axes/calibration; no reference labels; no OCR/DINO replay'))
        print(case,'suppressed',[(c['well'],round(c['point_px'][1],2),round(c['kept_point_px'][1],2)) for c in actions],flush=True)


if __name__=='__main__':main()
