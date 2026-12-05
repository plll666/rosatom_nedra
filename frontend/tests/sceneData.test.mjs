import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildSceneModel } from '../src/three/sceneData.ts';

const emptyOre = { top: null, bottom: null };
const layer = (bottom_elevation, description = 'Алевриты') => ({ bottom_elevation, description });
const well = (number, properties = {}) => ({
  number, mouth_elevation: 100, water_elevation: null, layers: [],
  uranium_001: emptyOre, uranium_below_001: emptyOre, ...properties,
});
const geom = (number, x, m_per_px = 0.1) => ({
  number, mouth: { x, y: 10 }, bottom: { x, y: 310 }, m_per_px,
});

test('keeps physical layer intervals, absolute water and depth-based ore in the same coordinates', () => {
  const { wells: [result], diagnostics } = buildSceneModel([
    well('07320', {
      water_elevation: 86,
      layers: [layer(95), layer(80, '   ')],
      uranium_001: { top: 0, bottom: 3 },
      uranium_below_001: { top: 22, bottom: 26 },
    }),
  ], { wells: [geom('07320', 280)] }, 1);
  assert.equal(result.number, '07320');
  assert.equal(result.bottomElevation, 70);
  assert.equal(result.waterElevation, 86);
  assert.deepEqual(result.ore, { topElevation: 100, bottomElevation: 97 });
  assert.deepEqual(result.lowOre, { topElevation: 78, bottomElevation: 74 });
  assert.deepEqual(result.layers.map(({ index, topDepth, bottomDepth, thickness }) =>
    [index, topDepth, bottomDepth, thickness]), [[0, 0, 5, 5], [1, 5, 20, 15]]);
  assert.equal(result.layers[1].description, 'Состав не определён');
  assert.deepEqual(diagnostics, []);
});

test('scopes a PDF to its page geometry and preserves neutral ordering without single-page calibration', () => {
  const rows = [well('A'), well('B'), well('C')];
  assert.deepEqual(buildSceneModel(rows, null, 2), { wells: [], diagnostics: [], needsPageGeometry: true });
  const onPage = buildSceneModel(rows, { wells: [geom('A', 230), geom('B', 80)] }, 2);
  assert.deepEqual(onPage.wells.map(({ number, x }) => [number, x]), [['B', 0], ['A', 1]]);
  const standalone = buildSceneModel(rows, null, 1);
  assert.deepEqual(standalone.wells.map(({ number, bottomElevation }) => [number, bottomElevation]), [
    ['A', null], ['B', null], ['C', null],
  ]);
});

test('rejects gaps, inverted intervals and out-of-borehole markers without changing the table', () => {
  const row = well('A', {
    water_elevation: 69,
    uranium_001: { top: 18, bottom: 17 },
    uranium_below_001: { top: 0, bottom: 31 },
    layers: [layer(98), layer(null), layer(94), layer(93), layer(96), layer(92), layer(91), layer(91), layer(69)],
  });
  const original = structuredClone(row);
  const { wells: [result], diagnostics } = buildSceneModel([row], { wells: [geom('A', 15)] }, 1);
  assert.deepEqual(result.layers.map(({ index, topElevation, bottomElevation }) =>
    [index, topElevation, bottomElevation]), [[0, 100, 98], [3, 94, 93], [6, 92, 91]]);
  assert.equal(result.waterElevation, null);
  assert.equal(result.ore, null);
  assert.equal(result.lowOre, null);
  assert.equal(diagnostics.length, 9);
  assert.deepEqual(row, original);
});
