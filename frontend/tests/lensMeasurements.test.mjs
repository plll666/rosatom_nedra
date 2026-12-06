import assert from 'node:assert/strict';
import { test } from 'node:test';
import { measureLens } from '../src/three/lensMeasurements.ts';
import { projectTrace } from '../src/three/sectionTraces.ts';

test('measures maximum vertical thickness at a shared X on an asymmetric lens', () => {
  const geometry = { wells: ['A', 'B'].map((number, index) => ({
    number, mouth: { x: 100 + 100 * index, y: 10 }, m_per_px: 0.1,
  })) };
  const wells = [{ number: 'A', x: 0, mouthElevation: 100 }, { number: 'B', x: 1, mouthElevation: 100 }];
  const left = { x: 100, y: 70 };
  const right = { x: 200, y: 70 };
  const projection = projectTrace({
    id: 'lens', name: 'Lens',
    roof: [left, { x: 125, y: 20 }, { x: 150, y: 40 }, right],
    base: [left, { x: 175, y: 100 }, right],
  }, geometry, wells);

  assert.ok(projection);
  // The lowest point is at scan X=175, but the greatest gap is at X=125,
  // where roof and base elevations are 99 and 93 m.
  assert.deepEqual(measureLens(projection), { minElevation: 91, maxElevation: 99, maxThickness: 6 });
  assert.equal(measureLens({ ...projection, base: projection.base.slice(1) }), null);
});
