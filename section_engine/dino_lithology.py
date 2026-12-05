"""Run the transferred OpenCV/DINOv2/motif cascade on saved automatic patches.

No reference workbook, manual interval or manual geological-body link is read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .lithology import load_catalog


def classify_result(result_path, patches_path, catalog_path, model_path, output, *, threads=4, batch_size=12):
    from .lithology_cascade import LithologyCascade

    start=time.perf_counter()
    result=json.loads(result_path.read_text())
    before=[(w['axis'],[(l['top_point_px'],l['bottom_point_px']) for l in w['layers']]) for w in result['wells']]
    catalog=load_catalog(catalog_path)
    if catalog['legend_id']!='appendix-23':raise ValueError('Explicit appendix-23 legend required')
    manifest=json.loads((patches_path/'manifest.json').read_text())
    cascade=LithologyCascade(model_path,threads=threads,batch_size=batch_size)
    print('Cascade model loaded',flush=True)
    reports=[]
    for well in result['wells']:
        for layer in well['layers']:
            patches=[]
            for record in manifest:
                if record['layer_id']!=layer['id']:continue
                with Image.open(patches_path/record['image']) as im, Image.open(patches_path/record['mask']) as mask:
                    rgb=np.array(im.convert('RGB'));valid=np.array(mask.convert('L'))
                patches.append(dict(image_rgb=rgb,valid_mask=valid,bbox=record['bbox'],side=record['side'],
                                    key=Path(record['image']).stem,valid_fraction=float(np.mean(valid>0))))
            classification=cascade.classify_layer(None,well,layer,patches,catalog)
            reports.append(dict(layer_id=layer['id'],well_id=well['id'],classification=classification))
        print(f'Cascade well {well["number"]["value"]}: {len(well["layers"])} intervals; {time.perf_counter()-start:.1f}s',flush=True)
    after=[(w['axis'],[(l['top_point_px'],l['bottom_point_px']) for l in w['layers']]) for w in result['wells']]
    assert before==after
    result['issues']=[i for i in result['issues'] if i['code']!='LEGEND_REQUIRED']
    result['issues'].append(dict(id='cascade-review-required',severity='warning',
        code='CASCADE_LITHOLOGY_REVIEW_REQUIRED',target_id=result['id'],
        message='OpenCV/DINOv2/штриховка по легенде приложения 23; назначения требуют проверки; ручная связь с телами не использовалась'))
    output.mkdir(parents=True,exist_ok=True)
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    diagnostics=dict(**cascade.info,elapsed_seconds=time.perf_counter()-start,stats=dict(cascade.stats),
        legend_id=catalog['legend_id'],geometry_unchanged=True,layer_summaries=cascade.layer_summaries,reports=reports,
        limitations=['No manual geological body fallback','No training or reference workbook used','Similarity is not probability'])
    (output/'lithology_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n')
    print('Cascade completed',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('result','patches','catalog','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--batch-size',type=int,default=12)
    a=p.parse_args()
    if a.threads<1 or a.batch_size<1:p.error('Positive threads and batch size required')
    classify_result(a.result,a.patches,a.catalog,a.model,a.output,threads=a.threads,batch_size=a.batch_size)


if __name__=='__main__':main()
