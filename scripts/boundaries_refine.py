"""Replay only new boundary stages on two images, with frozen automatic upstream data."""
from argparse import ArgumentParser
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from section_engine.boundary_recovery import recover_confirmed_dashes,PARAMETERS
from section_engine.contact_context import attach_boundary_paths
from section_engine.contact_provenance import filter_colored_contacts
from section_engine.dashed_contacts import find_dash_chains,intersect_dash_chains
from section_engine.layers import build_layers,contact_is_selected


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fixtures',type=Path,required=True,help='Root of portable CV handoff')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=['organizer','dataset','both'],default='both')
    args=p.parse_args()
    for case in ['organizer','dataset'] if args.case=='both' else [args.case]:
        started=time.perf_counter();run=args.fixtures/'runs/baseline'/case
        baseline=json.loads((run/'all/result.json').read_text());details=json.loads((run/'refined_geometry_diagnostics.json').read_text())
        with Image.open(args.fixtures/'data'/case/'section.jpg') as im:rgb=np.asarray(im.convert('RGB'))
        result=deepcopy(baseline);actions=[];stats=[];before_paths=after_paths=selected=0
        for profile in result['profiles']:
            wells=[w for w in result['wells'] if w['profile_id']==profile['id']]
            peers=[d for d in details if d.get('profile_id') in (None,profile['id'])]
            chains=[c for d in peers for c in d.get('chains',[])]
            dash_chains,dash_stats=find_dash_chains(rgb,profile['roi_bbox'],wells,{'candidates':peers})
            stats.append(dict(profile_id=profile['id'],**dash_stats))
            calibration=next(c for c in result['calibrations'] if c['profile_id']==profile['id'])
            for well in wells:
                detail=next(d for d in details if d.get('refined_axis')==well['axis'] and d.get('profile_id',well['profile_id'])==profile['id'])
                contacts=detail['contacts'];rejected=detail.setdefault('rejected_contacts',[])
                before_paths+=sum(bool(c.get('boundary_path_px')) for c in contacts if contact_is_selected(c))
                # Recover provenance from the old merge log. New runs retain it
                # directly in supporting_chain_ids in merge_profile_contacts.
                for item in rejected:
                    if item.get('reason')!='duplicate_profile_stroke' or not item.get('chain_id'):continue
                    owner=next((c for c in contacts if c['point_px']==item.get('kept_point_px')),None)
                    if owner is not None:
                        ids=owner.setdefault('supporting_chain_ids',[])
                        if item['chain_id'] not in ids:ids.append(item['chain_id'])
                changes=recover_confirmed_dashes(contacts,intersect_dash_chains(well['axis'],dash_chains),rejected)
                actions.extend(dict(well=well['number']['value'],**a) for a in changes)
                attach_boundary_paths(contacts,chains+dash_chains)
                filter_colored_contacts(rgb,contacts,rejected)
                # Geometry stays frozen unless a new contact has been confirmed.
                # Attaching provenance alone must not perturb stored intervals.
                if changes:
                    complete=detail.get('collar_marker') is not None and detail.get('bottom_marker') is not None
                    well['layers']=build_layers(well,contacts,calibration,complete)
                used={tuple(l['bottom_point_px']) for l in well['layers'][:-1]}
                for c in contacts:c['used_for_layers']=tuple(c['point_px']) in used and contact_is_selected(c)
                selected+=sum(contact_is_selected(c) for c in contacts)
                after_paths+=sum(bool(c.get('boundary_path_px')) for c in contacts if contact_is_selected(c))
            details.append(dict(kind='confirmed_dash_chains',profile_id=profile['id'],chains=dash_chains,stats=dash_stats))
        out=args.output/case
        write(out/'baseline.json',baseline);write(out/'result.json',result);write(out/'diagnostics.json',details)
        write(out/'summary.json',dict(actions=actions,selected_contacts=selected,path_contacts_before=before_paths,
            path_contacts_after=after_paths,dash_stats=stats,parameters=PARAMETERS,
            baseline_intervals=sum(len(w['layers']) for w in baseline['wells']),
            after_intervals=sum(len(w['layers']) for w in result['wells']),
            axes_and_calibration_unchanged=[w['axis'] for w in baseline['wells']]==[w['axis'] for w in result['wells']] and baseline['calibrations']==result['calibrations'],
            source_sha256={str(path.relative_to(args.fixtures)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [run/'all/result.json',run/'refined_geometry_diagnostics.json',args.fixtures/'data'/case/'section.jpg']},
            seconds=time.perf_counter()-started,inference_inputs='Image, frozen automatic geometry/diagnostics; no expert labels; no OCR/DINO replay'))
        print(case,len(actions),'recoveries; paths',before_paths,'->',after_paths,flush=True)


if __name__=='__main__':main()
