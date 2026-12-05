"""Recompute aggregation from saved patch answers, without OCR or neural inference."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image

from section_engine.lithology import load_catalog
from section_engine.patch_voting import aggregate_reports
from .benchmark_cv_refinement import assign, counts, patches_for, write


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        rgb = np.asarray(image.convert('RGB'))
    result = json.loads((args.run/'context/result.json').read_text())
    classification = deepcopy(json.loads((args.run/'context/classification.json').read_text()))
    diagnostics = json.loads((args.run/'refined_geometry_diagnostics.json').read_text())
    catalog = load_catalog(args.catalog)
    for well in result['wells']:
        for layer in well['layers']:
            patches = patches_for(rgb, result, diagnostics, well, layer, True)
            reports = classification['reports'][layer['id']]
            if [r['bbox'] for r in reports] != [p['bbox'] for p in patches]:
                raise ValueError('Sampling changed; saved patch predictions cannot be reused')
            summary = aggregate_reports(reports, patches)
            classification['summaries'][layer['id']] = summary
            assign(layer, well, reports, summary, catalog)
    write(args.run/'all/result.json', result)
    write(args.run/'all/classification.json', classification)
    summary_path = args.run/'summary.json'
    summary = json.loads(summary_path.read_text())
    summary['variants']['all'] = counts(result, classification)
    summary['aggregation_revision'] = 'bounded_quality_weights_no_density_prior'
    write(summary_path, summary)
    print(summary['variants']['all'])


if __name__ == '__main__':
    main()
