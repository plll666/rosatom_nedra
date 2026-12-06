import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { metricProfileLayout } from '../src/three/profileLayout.ts';
import { projectTrace } from '../src/three/sectionTraces.ts';

const sample = name => JSON.parse(readFileSync(new URL(`../../backend/app/sample/${name}`, import.meta.url), 'utf8'));
const { wells: anchors } = sample('geometry-anchors.json');
const { scale_start_x, scale_end_x, scale_length_m } = sample('manifest.json').directories[0].sheets[0].datum;
const scale = {
  source: 'sample_manifest', start_x_px: scale_start_x, end_x_px: scale_end_x, length_m: scale_length_m,
  m_per_px: scale_length_m / (scale_end_x - scale_start_x),
};
const wells = anchors.map(({ number }, x) => ({ number, x }));
const reference = {
  horizontal_scale: scale, origin_well: wells[0].number, relief_status: 'missing',
  wells: anchors.map(({ number, mouth }) => ({ number, distance_m: (mouth.x - anchors[0].mouth.x) * scale.m_per_px })),
};

function near(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} should equal ${expected}`);
}

test('centers real metric distances without changing well ordinals', () => {
  const layout = metricProfileLayout(wells, { ...reference, wells: [...reference.wells].reverse() });
  assert.ok(layout);
  const x = wells.map(well => layout.renderX(well.x));
  assert.equal((x[2] - x[0]).toFixed(2), '111.04'); // № 7320 to № 7321
  near(x[1] - x[0], 396 * scale.m_per_px);
  near(x[2] - x[1], 479 * scale.m_per_px);
  near(x[0], -layout.span / 2);
  near(x.at(-1), layout.span / 2);
  assert.deepEqual(wells.map(well => well.x), [0, 1, 2, 3, 4, 5]);
});

test('projects trace vertices metrically between the same wells, including skipped ordinals', () => {
  const sceneWells = [wells[0], wells[2], wells[3]].map(well => ({ ...well, mouthElevation: 100 }));
  const geometry = { wells: anchors.map(anchor => ({ ...anchor, m_per_px: .1 })) };
  const start = anchors[0].mouth.x;
  const between = (start + anchors[2].mouth.x) / 2;
  const end = anchors[3].mouth.x;
  const projected = projectTrace({ id: 'trace', name: 'Contact', roof: [start, between, end].map(x => ({ x, y: 600 })) },
    geometry, sceneWells);
  const layout = metricProfileLayout(sceneWells, reference);
  assert.ok(projected);
  assert.ok(layout);
  assert.deepEqual(projected.roof.map(point => point.x), [0, 1, 2, 3]);
  for (const [index, sheetX] of [start, between, anchors[2].mouth.x, end].entries()) {
    near(layout.renderX(projected.roof[index].x), (sheetX - start) * scale.m_per_px - layout.span / 2);
  }
});

test('requests conditional layout when the scale or model distances are inconsistent', () => {
  const withDistances = (distance, index = 1) => ({ ...reference,
    wells: reference.wells.map((well, position) => position === index ? { ...well, distance_m: distance } : well),
  });
  const invalidScales = [null, { ...scale, m_per_px: 0 }, { ...scale, end_x_px: scale.start_x_px },
    { ...scale, length_m: Infinity }, { ...scale, m_per_px: scale.m_per_px * 2 }];
  for (const invalid of [null, ...invalidScales.map(horizontal_scale => ({ ...reference, horizontal_scale })),
    { ...reference, wells: reference.wells.slice(1) }, { ...reference, wells: [...reference.wells, reference.wells[0]] },
    withDistances(NaN), withDistances(Infinity), withDistances(null), withDistances(0), withDistances(-1),
    withDistances(reference.wells[2].distance_m + 1)]) {
    assert.equal(metricProfileLayout(wells, invalid), null);
  }
});
