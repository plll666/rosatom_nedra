"""Validate OpenAPI, frontend type freshness and synthetic fixture consistency."""
import json
from pathlib import Path
from math import isclose

from jsonschema import Draft202012Validator, FormatChecker
from openapi_spec_validator import validate_spec
from generate_types import generate

ROOT = Path(__file__).resolve().parent
spec = json.loads((ROOT / 'openapi.json').read_text())
validate_spec(spec)
for filename, name in [('project', 'Project'), ('result', 'Result'), ('job', 'Job'),
                       ('corrections', 'CorrectionsRequest'), ('error', 'ApiError')]:
    data = json.loads((ROOT / 'examples' / (filename + '.json')).read_text())
    schema = {'$ref': '#/components/schemas/' + name, 'components': spec['components']}
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(data)
assert (ROOT / 'types.ts').read_text() == generate(), 'Run generate_types.py'
project = json.loads((ROOT / 'examples/project.json').read_text())
result = json.loads((ROOT / 'examples/result.json').read_text())
job = json.loads((ROOT / 'examples/job.json').read_text())
assert project['latest_result_id'] == result['id'] == job['result_id']
assert job['project_id'] == result['project_id'] == project['id']
assert job['result_revision'] == result['revision']
images = {image['id']: image for image in project['images']}
profiles = {profile['id']: profile for profile in result['profiles']}
calibrations = {c['profile_id']: c for c in result['calibrations']}
ids = []
def collect(node):
    if isinstance(node, dict):
        if 'id' in node: ids.append(node['id'])
        for value in node.values(): collect(value)
    elif isinstance(node, list):
        for value in node: collect(value)
collect(result)
assert len(ids) == len(set(ids)), 'Duplicate result entity/field IDs'
for well in result['wells']:
    image = images[well['image_id']]
    assert profiles[well['profile_id']]['image_id'] == image['id']
    c = calibrations[well['profile_id']]
    collar = well['collar_elevation_m']['value']
    assert isclose(collar - well['total_depth_m']['value'], well['bottom_elevation_m']['value'])
    assert isclose(collar - well['water_depth_m']['value'], well['water_elevation_m']['value'])
    for x, y in well['axis']:
        assert 0 <= x < image['width'] and 0 <= y < image['height']
    for interval in well['layers'] + well['ore_intervals']:
        assert interval['top_depth_m']['value'] < interval['bottom_depth_m']['value']
        for edge in ('top', 'bottom'):
            x, y = interval[edge + '_point_px']
            assert 0 <= x < image['width'] and 0 <= y < image['height']
            z = c['vertical_offset_m'] - c['vertical_m_per_px'] * y
            assert isclose(z, interval[edge + '_elevation_m']['value'])
            assert isclose(collar - z, interval[edge + '_depth_m']['value'])
corrections = json.loads((ROOT / 'examples/corrections.json').read_text())
for operation in corrections['operations']:
    if 'field_id' in operation: assert operation['field_id'] in ids
for issue in result['issues']: assert issue['target_id'] in ids
print('PASS: OpenAPI 3.1, five fixtures, generated TypeScript, IDs and geometric/metric consistency')
