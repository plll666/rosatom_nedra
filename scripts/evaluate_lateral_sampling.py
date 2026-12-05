"""Evaluate saved lateral sampling answers; reference workbook is read only here."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from .benchmark_cv_refinement import write
from .evaluate_cv_refinement import read_reference, organizer_metrics, dataset_metrics
from .compare_organizer_example import ordered_match, interval_distance


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--class-map',type=Path,required=True)
    p.add_argument('--manual-dataset',type=Path,required=True)
    args=p.parse_args()
    reference,excluded=read_reference(args.reference)
    mapping=json.loads(args.class_map.read_text())['class_name_correspondence']
    manual=json.loads(args.manual_dataset.read_text())
    report=dict(reference=str(args.reference),reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                excluded_reference_tail=excluded,class_name_correspondence=mapping,organizer={},dataset={})
    for case in ['organizer','dataset']:
        for name,filename in [('baseline','baseline.json'),('lateral','result.json')]:
            path=args.runs/case/filename
            if path.exists():
                result=json.loads(path.read_text())
                report[case][name]=organizer_metrics(result,reference,mapping) if case=='organizer' else dataset_metrics(result,manual)
    path=args.runs/'organizer/result.json'
    if path.exists():
        result=json.loads(path.read_text())
        decisions=json.loads((path.parent/'decisions.json').read_text())
        accepted={d['layer_id']:d for d in decisions if d['accepted']}
        additions=[]
        for well in result['wells']:
            ref=next((r for r in reference if r['number']==str(well['number']['value'])),None)
            layers=[dict(top_elevation_m=l['top_elevation_m']['value'],bottom_elevation_m=l['bottom_elevation_m']['value']) for l in well['layers']]
            pairs=ordered_match(ref['layers'],layers,interval_distance,1.) if ref else []
            matched={j:i for i,j,_ in pairs}
            for j,layer in enumerate(well['layers']):
                if layer['id'] not in accepted:continue
                r=ref['layers'][matched[j]] if j in matched else None
                expected=mapping.get(' '.join(r['description'].lower().replace('ё','е').split())) if r else None
                actual=layer['lithology_code']['value']
                additions.append(dict(well=well['number']['value'],layer_id=layer['id'],
                    actual_description=layer['lithology_description']['value'],actual_class=actual,
                    expected_description=r['description'] if r else None,expected_class=expected,
                    correct=actual==expected if expected is not None else None,
                    evaluable_at_1m=expected is not None))
        report['new_organizer_assignments']=additions
    write(args.runs/'evaluation.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
