"""Read-only evaluation of saved boundary results, separate from inference."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from .evaluate_cv_refinement import read_reference,organizer_metrics,dataset_metrics
from .boundaries_refine import write


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    a=p.parse_args()
    references,excluded=read_reference(a.fixtures/'data/organizer/expert.xlsx')
    mapping=json.loads((a.fixtures/'data/organizer/fixed_class_map.json').read_text())['class_name_correspondence']
    manual=json.loads((a.fixtures/'data/dataset/manual_geometry_agent.json').read_text())
    report=dict(reference_sha256=hashlib.sha256((a.fixtures/'data/organizer/expert.xlsx').read_bytes()).hexdigest(),
                excluded_reference_tail=excluded,organizer={},dataset={},note='Only boundary metrics are relevant: lithology is invalidated when intervals change.')
    for case in ['organizer','dataset']:
        for variant,filename in [('baseline','baseline.json'),('refined','result.json')]:
            result=json.loads((a.runs/case/filename).read_text())
            metric=organizer_metrics(result,references,mapping) if case=='organizer' else dataset_metrics(result,manual)
            if case=='organizer':
                for t in metric['tolerances']:
                    t['unmatched_output']=metric['output_layer_bottoms']-t['matched_bottoms']
                    t['missing_reference']=metric['reference_layer_bottoms']-t['matched_bottoms']
                    print(case,variant,t['tolerance_m'],'m:',t['matched_bottoms'],'/',metric['reference_layer_bottoms'],
                          'whole',t['whole_interval_geometry_matches'],'extra',t['unmatched_output'],'missing',t['missing_reference'])
            else:
                for t in metric['tolerances']:print(case,variant,t['tolerance_px'],'px:',t['matched'],'/',t['reference'],'extra',t['unmatched_output'])
            report[case][variant]=metric
    write(a.runs/'evaluation.json',report)


if __name__=='__main__':main()
