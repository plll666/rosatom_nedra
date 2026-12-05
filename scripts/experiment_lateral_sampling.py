"""Try measured distant layer windows on unanswered intervals only; no app or GT input."""
from argparse import ArgumentParser
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from section_engine.lateral_sampling import PARAMS, distant_layer_patches, ocr_boxes
from section_engine.lithology import load_catalog
from section_engine.patch_voting import aggregate_reports
from .benchmark_cv_refinement import assign, diagnostics_for, patches_for, write


def geometry(result):
    return [(w['id'], w['axis'], [(l['id'], l['top_point_px'], l['bottom_point_px'],
                                 l['top_elevation_m'], l['bottom_elevation_m']) for l in w['layers']]) for w in result['wells']]


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    started=time.perf_counter()
    baseline=json.loads((args.run/'all/result.json').read_text())
    prior=json.loads((args.run/'all/classification.json').read_text())
    diagnostics=json.loads((args.run/'refined_geometry_diagnostics.json').read_text())
    with Image.open(args.image) as im: rgb=np.asarray(im.convert('RGB'))
    chains=[c for d in diagnostics for c in d.get('chains',[])]
    boxes=ocr_boxes(diagnostics)
    original_geometry=deepcopy(geometry(baseline))
    args.output.mkdir(parents=True,exist_ok=True)
    inventory=[]; samples={}
    for well in baseline['wells']:
        detail=diagnostics_for(well,diagnostics)
        roi=next(p['roi_bbox'] for p in baseline['profiles'] if p['id']==well['profile_id'])
        for layer in well['layers']:
            if layer['lithology_description']['value'] is not None:continue
            patches,diag=distant_layer_patches(rgb,well,layer,detail['contacts'],chains,baseline['wells'],roi,boxes)
            inventory.append(dict(well=well['number']['value'],layer_id=layer['id'],
                                  local_reason=prior['summaries'][layer['id']]['reason'],**diag))
            samples[layer['id']]=patches
    write(args.output/'inventory.json',inventory)
    print(dict(unanswered=len(inventory),with_distant_windows=sum(bool(p) for p in samples.values()),
               with_two_distant_windows=sum(len(p)>=2 for p in samples.values()),
               distant_windows=sum(map(len,samples.values()))),flush=True)
    # Save only a few representative masks for visual review, not hundreds of previews.
    previews=[]
    for lid,patches in samples.items():
        if len(patches)<2:continue
        for p in patches[:2]:
            name=lid+'-'+p['key'];directory=args.output/'patches';directory.mkdir(exist_ok=True)
            Image.fromarray(p['image_rgb']).save(directory/(name+'.png'))
            Image.fromarray(p['valid_mask']).save(directory/(name+'-mask.png'))
            previews.append(dict(layer_id=lid,image='patches/'+name+'.png',mask='patches/'+name+'-mask.png',bbox=p['bbox']))
        if len(previews)>=6:break
    write(args.output/'preview_manifest.json',previews)
    if args.prepare_only:return
    if args.model is None:parser.error('--model required for classification')
    catalog=load_catalog(args.catalog)
    from section_engine.lithology_cascade import LithologyCascade
    cascade=LithologyCascade(args.model,threads=4)
    result=deepcopy(baseline); decisions=[];answers={}
    for well in result['wells']:
        for layer in well['layers']:
            lid=layer['id'];extra=samples.get(lid,[])
            if len(extra)<2:continue
            temporary=deepcopy(layer)
            reports=cascade.classify_layer(rgb,well,temporary,extra,catalog)
            local=patches_for(rgb,result,diagnostics,well,layer,True)
            old=deepcopy(prior['reports'][lid])
            if [r['bbox'] for r in old]!=[p['bbox'] for p in local]:
                raise ValueError('Local patch snapshot differs')
            combined=old+reports
            summary=aggregate_reports(combined,local+extra)
            winner=summary['class_id']
            extra_support=sum(r.get('vote_eligible',False) and r['class_id']==winner for r in combined[len(old):]) if winner else 0
            accepted=summary['accepted'] and extra_support>=2
            if accepted:assign(layer,well,combined,summary,catalog)
            decision=dict(well=well['number']['value'],layer_id=lid,accepted=accepted,
                          class_id=winner if accepted else None,additional_support=extra_support,summary=summary,
                          samples=[dict(bbox=p['bbox'],side=p['side'],distance_px=p['distance_px'],
                                        boundary_support=p['boundary_support']) for p in extra])
            decisions.append(decision);answers[lid]=combined
            print(well['number']['value'],lid.rsplit('-',1)[-1],len(extra),'accepted' if accepted else 'abstain',winner,flush=True)
            write(args.output/'decisions.json',decisions)
            write(args.output/'result.json',result)
    assert geometry(result)==original_geometry
    for old,new in zip(baseline['wells'],result['wells']):
        for a,b in zip(old['layers'],new['layers']):
            if a['lithology_description']['value'] is not None:assert a==b
    before=sum(bool(l['lithology_description']['value']) for w in baseline['wells'] for l in w['layers'])
    after=sum(bool(l['lithology_description']['value']) for w in result['wells'] for l in w['layers'])
    write(args.output/'baseline.json',baseline);write(args.output/'result.json',result)
    write(args.output/'answers.json',answers)
    write(args.output/'summary.json',dict(baseline_named=before,after_named=after,new_assignments=after-before,
        attempted_intervals=len(decisions),unanswered=len(inventory),remaining_unanswered=len(inventory)-(after-before),
        parameters=PARAMS,geometry_unchanged=True,previous_names_unchanged=True,
        image=str(args.image),image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
        baseline_result_sha256=hashlib.sha256((args.run/'all/result.json').read_bytes()).hexdigest(),
        model=cascade.info,catalog=str(args.catalog),seconds=time.perf_counter()-started,
        inference_inputs='image, saved automatic geometry/predictions, explicit legend, frozen model; no reference labels'))


if __name__=='__main__':main()
