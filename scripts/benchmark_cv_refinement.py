"""Image-only baseline/refinement run. Evaluation is deliberately a separate command."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from rapidocr_onnxruntime import RapidOCR

from section_engine.contact_context import refine_contact_selection, attach_boundary_paths
from section_engine.contact_provenance import filter_colored_contacts
from section_engine.layers import build_layers, sample_layer_patches
from section_engine.lithology import load_catalog
from section_engine.lithology_cascade import LithologyCascade
from section_engine.patch_voting import aggregate_reports
from section_engine.profiles import extract_document


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def assign(layer, well, reports, summary, catalog):
    winner = summary['class_id']
    classes = {item['class_id']: item['description'] for item in catalog['classes']}
    evidence = [dict(image_id=well['image_id'], bbox=r['bbox'], point=None,
                     method='opencv_dinov2_motifs_'+('strict_majority' if summary['reason'] == 'strict_majority' else 'quality_majority'), raw_text=classes[winner], inferred=True)
                for r in reports if winner and r['class_id'] == winner and r.get('vote_eligible', True)]
    for name, value in [('lithology_code', winner), ('lithology_description', classes.get(winner))]:
        layer[name].update(value=value, status='needs_review' if value else 'missing', confidence=None, evidence=evidence)


def diagnostics_for(well, diagnostics):
    return next(d for d in diagnostics if d.get('refined_axis') == well['axis']
                and d.get('profile_id', well['profile_id']) == well['profile_id'])


def patches_for(rgb, result, diagnostics, well, layer, adaptive):
    roi = next(p['roi_bbox'] for p in result['profiles'] if p['id'] == well['profile_id'])
    return sample_layer_patches(rgb, well, layer, diagnostics_for(well, diagnostics)['contacts'], roi, adaptive=adaptive)


def classify(rgb, result, diagnostics, cascade, catalog, *, adaptive, quality, cache):
    output = deepcopy(result)
    summaries, classifications, patch_records = {}, {}, {}
    for well in output['wells']:
        for layer in well['layers']:
            patches = patches_for(rgb, output, diagnostics, well, layer, adaptive)
            digest = hashlib.sha256()
            for patch in patches:
                digest.update(patch['image_rgb'].tobytes()); digest.update(patch['valid_mask'].tobytes())
                digest.update(str(patch['bbox']).encode())
            key = digest.hexdigest()
            if key in cache:
                reports = deepcopy(cache[key])
            else:
                reports = cascade.classify_layer(rgb, well, layer, patches, catalog)
                cache[key] = deepcopy(reports)
            summary = aggregate_reports(reports, patches, quality_voting=quality)
            assign(layer, well, reports, summary, catalog)
            summaries[layer['id']] = summary
            classifications[layer['id']] = reports
            patch_records[layer['id']] = [dict(bbox=p['bbox'], side=p['side'], valid_fraction=p['valid_fraction'],
                valid_area_px=int(np.count_nonzero(p['valid_mask']))) for p in patches]
        print(f'well {well["number"]["value"]}: {len(well["layers"])} intervals', flush=True)
    return output, dict(summaries=summaries, reports=classifications, patches=patch_records)


def refine_geometry(result, diagnostics, rgb):
    result, diagnostics = deepcopy(result), deepcopy(diagnostics)
    actions = []
    for well in result['wells']:
        diagnostic = diagnostics_for(well, diagnostics)
        contacts = diagnostic['contacts']
        refine_contact_selection(rgb, contacts, diagnostic.setdefault('rejected_contacts', []))
        filter_colored_contacts(rgb, contacts, diagnostic['rejected_contacts'])
        actions.extend(dict(well=well['number']['value'], point_px=c['point_px'], **c['context_evidence'])
                       for c in contacts if c.get('context_evidence', {}).get('action') != 'preserve' and c.get('context_evidence'))
        calibration = next(c for c in result['calibrations'] if c['profile_id'] == well['profile_id'])
        complete = diagnostic.get('collar_marker') is not None and diagnostic.get('bottom_marker') is not None
        well['layers'] = build_layers(well, contacts, calibration, complete)
        used = {tuple(layer['bottom_point_px']) for layer in well['layers'][:-1]}
        for contact in contacts:
            contact['used_for_layers'] = tuple(contact['point_px']) in used
    return result, diagnostics, actions


def counts(result, classification):
    summaries = list(classification['summaries'].values())
    return dict(wells=len(result['wells']), intervals=len(summaries),
                named=sum(bool(l['lithology_description']['value']) for w in result['wells'] for l in w['layers']),
                no_windows=sum(s['windows'] == 0 for s in summaries),
                no_answer=sum(not s['accepted'] for s in summaries),
                windows=sum(s['windows'] for s in summaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--geometry-result', type=Path)
    parser.add_argument('--geometry-diagnostics', type=Path)
    parser.add_argument('--baseline-result', type=Path)
    parser.add_argument('--baseline-diagnostics', type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    with Image.open(args.image) as image:
        rgb = np.asarray(image.convert('RGB'))
    geometry_path = args.output / 'geometry.json'
    if bool(args.geometry_result) != bool(args.geometry_diagnostics):
        parser.error('--geometry-result and --geometry-diagnostics must be supplied together')
    if args.geometry_result:
        geometry = json.loads(args.geometry_result.read_text())
        diagnostic_data = json.loads(args.geometry_diagnostics.read_text())
        diagnostics = diagnostic_data['candidates'] if isinstance(diagnostic_data, dict) else diagnostic_data
        write(geometry_path, geometry); write(args.output / 'geometry_diagnostics.json', diagnostics)
    elif geometry_path.exists():
        geometry = json.loads(geometry_path.read_text())
        diagnostics = json.loads((args.output / 'geometry_diagnostics.json').read_text())
    else:
        print('extract geometry', flush=True)
        engine = RapidOCR(text_score=.1, use_cls=False, intra_op_num_threads=2, inter_op_num_threads=1, max_side_len=2000)
        geometry, diagnostics = extract_document(rgb, engine, contact_method='profile_dotted', refine_boundaries=False)
        errors = [d for d in diagnostics if d.get('reason') == 'extraction_error']
        if errors:
            raise RuntimeError(errors)
        write(geometry_path, geometry); write(args.output / 'geometry_diagnostics.json', diagnostics)
    chains = [chain for detail in diagnostics for chain in detail.get('chains', [])]
    for well in geometry['wells']:
        attach_boundary_paths(diagnostics_for(well, diagnostics)['contacts'], chains)
    refined, refined_diagnostics, actions = refine_geometry(geometry, diagnostics, rgb)
    write(args.output / 'refined_geometry.json', refined)
    write(args.output / 'refined_geometry_diagnostics.json', refined_diagnostics)
    write(args.output / 'boundary_actions.json', actions)
    print('load cascade', flush=True)
    catalog = load_catalog(args.catalog)
    cascade = LithologyCascade(args.model, threads=4, quality_voting=False)
    cache = {}
    results = {}
    for name, source, details, adaptive, quality in [
        ('baseline', geometry, diagnostics, False, False),
        ('sampling', geometry, diagnostics, True, False),
        ('context', refined, refined_diagnostics, True, False),
        ('all', refined, refined_diagnostics, True, True)]:
        print(name, flush=True)
        result_file = args.output / name / 'result.json'
        class_file = args.output / name / 'classification.json'
        if result_file.exists() and class_file.exists():
            output = json.loads(result_file.read_text()); classification = json.loads(class_file.read_text())
        elif name == 'baseline' and args.baseline_result and args.baseline_diagnostics:
            candidate = json.loads(args.baseline_result.read_text())
            old = json.loads(args.baseline_diagnostics.read_text())
            old_geometry = [(w['number']['value'], w['axis'], [l['bottom_point_px'] for l in w['layers']]) for w in candidate['wells']]
            new_geometry = [(w['number']['value'], w['axis'], [l['bottom_point_px'] for l in w['layers']]) for w in geometry['wells']]
            if old_geometry != new_geometry:
                raise ValueError('Cached baseline geometry differs; rerun without baseline cache')
            output, classification = candidate, dict(summaries=old['layer_summaries'], reports={}, patches={})
        else:
            output, classification = classify(rgb, source, details, cascade, catalog, adaptive=adaptive, quality=quality, cache=cache)
        write(result_file, output); write(class_file, classification)
        results[name] = counts(output, classification)
        print(name, results[name], flush=True)
    write(args.output / 'summary.json', dict(image=str(args.image), image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
        catalog=str(args.catalog), model=cascade.info, variants=results, boundary_actions=actions,
        seconds=time.perf_counter()-started, inference_inputs='image, model, explicit legend; no evaluation labels'))
    overlay = Image.fromarray(rgb).copy(); draw = ImageDraw.Draw(overlay)
    for name, color, delta in [('baseline', (210, 40, 160), -15), ('all', (0, 140, 50), 15)]:
        output = json.loads((args.output / name / 'result.json').read_text())
        for well in output['wells']:
            for layer in well['layers'][:-1]:
                x, y = layer['bottom_point_px']; draw.line((x-40+delta, y, x+40+delta, y), fill=color, width=3)
    overlay.thumbnail((2400, 1700)); overlay.save(args.output / 'boundaries.png')


if __name__ == '__main__':
    main()
