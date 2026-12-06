import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildSceneModel, interpretCorrelations, layerRef, updateLink } from '../src/three/sceneData.ts';
import { detachWellAnchors, validLens, projectTrace, ribbonBounds, resolveTrace } from '../src/three/sectionTraces.ts';

const emptyOre = { top: null, bottom: null };
const layer = (bottom_elevation, description = 'Алевриты') => ({ bottom_elevation, description });
const well = (number, properties = {}) => ({
  number, mouth_elevation: 100, water_elevation: null, layers: [],
  uranium_001: emptyOre, uranium_below_001: emptyOre, ...properties,
});
const geom = (number, x, m_per_px = 0.1) => ({
  number, mouth: { x, y: 10 }, bottom: { x, y: 310 }, m_per_px,
});

test('rejects a suggestion and replaces a previous link when either endpoint is reused for the same pair of wells', () => {
  const model = buildSceneModel([
    well('A', { layers: [layer(93), layer(80, 'Глины')] }),
    well('B', { layers: [layer(95), layer(89, 'Пески'), layer(80, 'Глины')] }),
  ], { wells: [geom('A', 100), geom('B', 200)] }, 1);
  const [aWell, bWell] = model.wells;
  const a = layerRef(aWell, aWell.layers[0]);
  const b = layerRef(bWell, bWell.layers[0]);
  const alternate = layerRef(bWell, bWell.layers[1]);
  let decisions = updateLink([], { a, b, status: 'confirmed' });
  decisions = updateLink(decisions, { a, b: alternate, status: 'confirmed' });
  assert.equal(decisions.length, 1);
  assert.deepEqual(interpretCorrelations(model, decisions).map(link => [link.right.index, link.status]),
    [[2, undefined], [1, 'confirmed']]);
  decisions = updateLink(decisions, { a, b, status: 'rejected' });
  assert.deepEqual(interpretCorrelations(model, decisions).map(link => [link.right.index, link.status]),
    [[2, undefined], [1, 'confirmed'], [0, 'rejected']]);
});

test('moves a snapped point when the source layer placement changes', () => {
  const trace = { id: 'trace', name: 'Contact',
    roof: [{ x: 100, y: 120 }, { x: 200, y: 150, anchor: { number: 'B', index: 0 } }] };
  const geometry = { wells: [{ ...geom('B', 200), layers: [{ x: 200, y: 150, index: 0 }] }],
    manual_layers: { B: [{ x: 204, y: 153, index: 0 }] } };
  assert.deepEqual(resolveTrace(trace, geometry).roof[1], { x: 204, y: 153, index: 0, anchor: { number: 'B', index: 0 } });
});

test('projects lens tips together and honors the intervening well calibration', () => {
  const geometry = { wells: [geom('A', 100), geom('B', 200, .2), geom('C', 400)] };
  const { wells } = buildSceneModel([well('A'), well('B'), well('C')], geometry, 1);
  const roof = [{ x: 150, y: 30 }, { x: 350, y: 30 }];
  const base = [roof[0], { x: 250, y: 50 }, roof[1]];
  assert.equal(validLens(roof, base), true);
  assert.equal(validLens(roof, [roof[0], { x: 250, y: 20 }, roof[1]]), false);
  const projected = projectTrace({ id: 'lens', name: 'Lens', roof, base }, geometry, wells);
  assert.deepEqual(projected.roof[0], projected.base[0]);
  assert.deepEqual(projected.roof.at(-1), projected.base.at(-1));
  assert.deepEqual(projected.roof.find(point => point.x === 1), { x: 1, y: 96 });
  assert.ok(projected.base.find(point => point.x === 1).y < 96);
  assert.equal(projectTrace({ id: 'line', name: 'Line', roof: [{ x: 90, y: 30 }, roof[1]] }, geometry, wells), null);
});

test('clips a ribbon to the observed overlap and rejects crossed boundaries', () => {
  const roof = [{ x: 10, y: 10 }, { x: 40, y: 10 }];
  const base = [{ x: 20, y: 20 }, { x: 50, y: 26 }];
  assert.deepEqual(ribbonBounds(roof, base), {
    roof: [{ x: 20, y: 10 }, { x: 40, y: 10 }],
    base: [{ x: 20, y: 20 }, { x: 40, y: 24 }],
  });
  assert.equal(ribbonBounds(roof, [{ x: 20, y: 20 }, { x: 40, y: 8 }]), null);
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
  const missing = buildSceneModel(rows, null, 2);
  assert.equal(missing.needsPageGeometry, true);
  assert.equal(missing.wells.length, 0);
  assert.equal(missing.diagnostics.length, 3);
  const onPage = buildSceneModel(rows, { wells: [geom('A', 230), geom('B', 80)] }, 2);
  assert.deepEqual(onPage.wells.map(({ number, x }) => [number, x]), [['B', 0], ['A', 1]]);
  assert.match(onPage.diagnostics[0], /C.*не показана/);
  const standalone = buildSceneModel(rows, null, 1);
  assert.deepEqual(standalone.wells.map(({ number, bottomElevation }) => [number, bottomElevation]), [
    ['A', null], ['B', null], ['C', null],
  ]);
});

test('reports a table well excluded by partial geometry on a single image', () => {
  const model = buildSceneModel([well('A'), well('B')], { wells: [geom('A', 100)] }, 1);
  assert.deepEqual(model.wells.map(item => item.number), ['A']);
  assert.match(model.diagnostics[0], /B.*нет калибровки.*не показана/);
});

test('renders observed OCR boundaries without filling missing measured table values', () => {
  const row = well('A', { layers: [layer(null), layer(80)] });
  const original = structuredClone(row);
  const model = buildSceneModel([row], { wells: [{ ...geom('A', 100), layers: [
    { index: 0, source: 'ocr_boundary', estimated_elevation: 92 },
  ] }] }, 1);
  assert.deepEqual(model.wells[0].layers.map(item => [item.topElevation, item.bottomElevation, item.estimated]),
    [[100, 92, true], [92, 80, true]]);
  assert.match(model.diagnostics[0], /оценены/);
  assert.deepEqual(row, original);
});

test('freezes both contour lines before deletion can reuse their old layer index', () => {
  const oldGeometry = { wells: [{ ...geom('B', 200), layers: [{ index: 0, x: 200, y: 150 }] }],
    manual_layers: { B: [{ index: 0, x: 202, y: 153 }] } };
  const trace = { id: 't', name: 'T', roof: [{ x: 100, y: 120 }, { x: 200, y: 150, anchor: { number: 'B', index: 0 } }] };
  const detached = detachWellAnchors(trace, 'B', oldGeometry);
  assert.deepEqual(detached.roof[1], { x: 202, y: 153 });
  const next = { wells: [{ ...geom('B', 200), layers: [{ index: 0, x: 200, y: 190 }] }] };
  assert.deepEqual(resolveTrace(detached, next).roof[1], { x: 202, y: 153 });
  assert.ok(trace.roof[1].anchor);
});

test('links matching overlapping layers in profile order without jumping over a missing well', () => {
  const rows = [
    well('C', { layers: [layer(93, 'Алевриты'), layer(88, 'Пески'), layer(80, 'Алевриты')] }),
    well('B', { layers: [layer(94, '  АЛЕВРИТЫ '), layer(87, 'Глины'), layer(82), layer(75, '')] }),
    well('A', { layers: [layer(98), layer(90, '')] }),
  ];
  const { correlations } = buildSceneModel(rows, {
    wells: [geom('C', 230), geom('B', 180), geom('missing', 115), geom('A', 80)],
  }, 1);
  assert.deepEqual(correlations.map(({ leftWell, rightWell, left, right }) =>
    [leftWell.number, rightWell.number, left.index, right.index]), [['B', 'C', 0, 0], ['B', 'C', 2, 2]]);
  assert.deepEqual(buildSceneModel(rows, null, 1).correlations, []);
});

test('assigns a distinct color to each known lithology even beyond the base palette', () => {
  const uniqueLayers = Array.from({ length: 20 }, (_, index) => layer(99 - index, `Порода ${index}`));
  const { wells: [first, second] } = buildSceneModel([
    well('A', { layers: uniqueLayers }),
    well('B', { layers: [layer(99, '  ПОРОДА  4 '), layer(98, '')] }),
  ], null, 1);

  const colors = new Set(first.layers.map(item => item.color));
  assert.equal(colors.size, uniqueLayers.length);
  assert.equal(second.layers[0].color, first.layers[4].color);
  assert.equal(second.layers[1].color, '#a9afad');
  assert.equal(colors.has(second.layers[1].color), false);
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
