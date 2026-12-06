import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildOreBodies, layerVolume, oreLensVolume } from '../src/three/sceneVolumes.ts';

function closedVolume(mesh) {
  assert.ok(mesh);
  const edges = new Map();
  let volume = 0;
  const point = index => mesh.positions.slice(index * 3, index * 3 + 3);
  for (let index = 0; index < mesh.indices.length; index += 3) {
    const [a, b, c] = mesh.indices.slice(index, index + 3);
    for (const [from, to] of [[a, b], [b, c], [c, a]]) {
      const id = [Math.min(from, to), Math.max(from, to)].join(':');
      const edge = edges.get(id) ?? { count: 0, direction: 0 };
      edge.count++;
      edge.direction += from < to ? 1 : -1;
      edges.set(id, edge);
    }
    const [ax, ay, az] = point(a), [bx, by, bz] = point(b), [cx, cy, cz] = point(c);
    const normal = [(by - ay) * (cz - az) - (bz - az) * (cy - ay),
      (bz - az) * (cx - ax) - (bx - ax) * (cz - az),
      (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)];
    assert.ok(Math.hypot(...normal) > 1e-9, 'Every triangle has positive area');
    volume += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6;
  }
  for (const edge of edges.values()) assert.deepEqual(edge, { count: 2, direction: 0 });
  assert.ok(volume > 0, 'Faces point outwards and enclose a positive volume');
  return volume;
}

test('joins exact layer roofs and floors with a closed sloping volume, preserving its metric thickness', () => {
  const left = { topElevation: 120, bottomElevation: 110 };
  const right = { topElevation: 116, bottomElevation: 102 };
  const mesh = layerVolume(left, right, -10, 30, 2, 120);
  assert.ok(mesh);
  const vertices = Array.from({ length: mesh.positions.length / 3 }, (_, index) => mesh.positions.slice(index * 3, index * 3 + 3));
  assert.deepEqual([...new Set(vertices.filter(([x]) => x === -10).map(([, y]) => y))].sort((a, b) => b - a), [0, -10]);
  assert.deepEqual([...new Set(vertices.filter(([x]) => x === 30).map(([, y]) => y))].sort((a, b) => b - a), [-4, -18]);
  assert.ok(Math.abs(closedVolume(mesh) - 40 * (10 + 14) / 2 * 4) < 1e-9);
  assert.deepEqual(left, { topElevation: 120, bottomElevation: 110 });
  assert.deepEqual(right, { topElevation: 116, bottomElevation: 102 });
});

test('does not invent a body for reversed positions, missing heights, zero thickness or an invalid width', () => {
  const interval = { topElevation: 10, bottomElevation: 0 };
  assert.equal(layerVolume(interval, interval, 2, 1, 1), null);
  assert.equal(layerVolume(interval, interval, 1, 1, 1), null);
  assert.equal(layerVolume(interval, { topElevation: NaN, bottomElevation: 0 }, 0, 1, 1), null);
  assert.equal(layerVolume(interval, { topElevation: 0, bottomElevation: 0 }, 0, 1, 1), null);
  assert.equal(layerVolume(interval, interval, 0, 1, 0), null);
  assert.equal(layerVolume(interval, interval, 0, 1, Infinity), null);
});

const station = (number, x, topElevation, bottomElevation) => ({ number, x, topElevation, bottomElevation });
const vertices = mesh => Array.from({ length: mesh.positions.length / 3 }, (_, index) => mesh.positions.slice(index * 3, index * 3 + 3));

test('an isolated ore interval becomes a closed lens with pinched tips and its exact measured roof and base', () => {
  const observed = station('A', 10, 100, 90);
  const mesh = oreLensVolume([observed], 3, 8, 6, 100);
  assert.ok(closedVolume(mesh) > 0);
  const points = vertices(mesh), measured = points.filter(([x]) => x === observed.x);
  assert.equal(Math.max(...measured.map(([, y]) => y)), 0);
  assert.equal(Math.min(...measured.map(([, y]) => y)), -10);
  assert.deepEqual(points.filter(([x]) => x === 2), [[2, -5, 0]]);
  assert.deepEqual(points.filter(([x]) => x === 16), [[16, -5, 0]]);
  assert.ok(points.filter(([x]) => x < 10).every(([, y, z]) => y > -10 && y < 0 && Math.abs(z) < 3));
  // Every cap vertex lies on an ellipsoid, rather than a straight or pointed cone.
  for (const [x, y, z] of points) {
    const horizontalRadius = x < 10 ? 8 : 6;
    const equation = ((x - 10) / horizontalRadius) ** 2 + ((y + 5) / 5) ** 2 + (z / 3) ** 2;
    assert.ok(Math.abs(equation - 1) < 1e-12);
  }
  const outline = Array.from({ length: mesh.outline.length / 3 }, (_, index) => mesh.outline.slice(index * 3, index * 3 + 3));
  assert.ok(outline.every(([, , z]) => z === 0));
  for (const [x, y] of outline) {
    const horizontalRadius = x < 10 ? 8 : 6;
    assert.ok(Math.abs(((x - 10) / horizontalRadius) ** 2 + ((y + 5) / 5) ** 2 - 1) < 1e-12);
  }
  assert.deepEqual(observed, station('A', 10, 100, 90));
});

test('a continuous ore body preserves the measured interval at every well and stays a closed manifold', () => {
  const observations = [station('A', 0, 100, 90), station('B', 20, 95, 83), station('C', 70, 92, 80)];
  const original = structuredClone(observations);
  const mesh = oreLensVolume(observations, 4, 8, 8, 100);
  assert.ok(closedVolume(mesh) > 0);
  const points = vertices(mesh);
  for (const observed of observations) {
    const measured = points.filter(([x]) => x === observed.x);
    assert.equal(Math.max(...measured.map(([, y]) => y)), observed.topElevation - 100);
    assert.equal(Math.min(...measured.map(([, y]) => y)), observed.bottomElevation - 100);
  }
  assert.deepEqual(observations, original);
});

const interval = (topElevation = 100, bottomElevation = 90) => ({ topElevation, bottomElevation });
const well = (number, x, ore = null, lowOre = null) => ({ number, x, mouthElevation: 120,
  bottomElevation: 60, waterElevation: null, layers: [], ore, lowOre });
const bodySummary = wells => buildOreBodies(wells).map(body => [body.category, body.stations.map(item => item.number)]);

test('connects only neighboring overlapping ore intervals within the same category and retains isolated lenses', () => {
  const wells = [well('A', 0, interval(), interval(104, 92)), well('B', 1, interval(96, 88), interval(98, 85)),
    well('C', 2, interval(89, 78), interval(80, 75))];
  const original = structuredClone(wells);
  assert.deepEqual(bodySummary(wells), [['ore', ['A', 'B', 'C']], ['lowOre', ['A', 'B']], ['lowOre', ['C']]]);
  assert.deepEqual(wells, original);
});

test('does not bridge a hidden, absent or missing well, a missing interval, a disjoint height or a category change', () => {
  assert.deepEqual(bodySummary([well('A', 0, interval()), well('B', 1), well('C', 2, interval())]),
    [['ore', ['A']], ['ore', ['C']]]);
  assert.deepEqual(bodySummary([well('A', 0, interval()), well('C', 2, interval())]),
    [['ore', ['A']], ['ore', ['C']]]);
  assert.deepEqual(bodySummary([well('A', 0, interval()), well('B', 1, interval(90, 80))]),
    [['ore', ['A']], ['ore', ['B']]]);
  assert.deepEqual(bodySummary([well('A', 0, interval()), well('B', 1, null, interval())]),
    [['ore', ['A']], ['lowOre', ['B']]]);
});

test('rejects invalid or reversed ore observations and invalid lens dimensions without inventing geometry', () => {
  const observed = station('A', 10, 100, 90);
  for (const observations of [[], [station('A', 0, 90, 90)], [station('A', 0, NaN, 80)],
    [observed, station('B', 10, 98, 85)], [observed, station('B', 5, 98, 85)]]) {
    assert.equal(oreLensVolume(observations, 3, 8, 8), null);
  }
  for (const [depth, left, right] of [[0, 8, 8], [3, 0, 8], [3, 8, -1], [Infinity, 8, 8]]) {
    assert.equal(oreLensVolume([observed], depth, left, right), null);
  }
  assert.deepEqual(bodySummary([well('A', 0, interval()), well('B', 1, interval(100, 110)),
    well('C', 2, interval())]), [['ore', ['A']], ['ore', ['C']]]);
});
