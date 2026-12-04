"""Generate frontend types from the checked-in OpenAPI schemas (stdlib only)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def render(schema):
    if '$ref' in schema:
        return schema['$ref'].split('/')[-1]
    if 'enum' in schema:
        return ' | '.join(json.dumps(value) for value in schema['enum'])
    if 'oneOf' in schema or 'anyOf' in schema:
        return ' | '.join(render(item) for item in schema.get('oneOf', schema.get('anyOf')))
    kind = schema['type']
    if kind == 'object':
        required = schema.get('required', [])
        return '{\n' + ''.join(
            f'  {key}{"" if key in required else "?"}: {render(value)};\n'
            for key, value in schema['properties'].items()
        ) + '}'
    if kind == 'array':
        if 'maxItems' in schema and schema.get('minItems') == schema['maxItems']:
            return '[' + ', '.join(render(schema['items']) for _ in range(schema['maxItems'])) + ']'
        return '(' + render(schema['items']) + ')[]'
    return {'string': 'string', 'number': 'number', 'integer': 'number',
            'boolean': 'boolean', 'null': 'null'}[kind]


def generate():
    schemas = json.loads((ROOT / 'openapi.json').read_text())['components']['schemas']
    return ('// Generated from openapi.json by contracts/generate_types.py. Do not edit manually.\n\n'
            + '\n\n'.join(f'export type {name} = {render(schema)};'
                            for name, schema in schemas.items()) + '\n')


if __name__ == '__main__':
    (ROOT / 'types.ts').write_text(generate())
