import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { findLensCrossings } from '../src/three/lensCrossings.ts';
import { demoTrace, resolveTrace } from '../src/three/sectionTraces.ts';

const point = (x, y) => ({ x, y });
const lens = {
  roof: [point(10, 10), point(20, 0), point(30, 10)],
  base: [point(10, 10), point(20, 20), point(30, 10)],
};
const well = (mouth, bottom, number = '7351') => ({ number, mouth, bottom, m_per_px: 0.5 });
const intersect = (mouth, bottom) => findLensCrossings(lens, [well(mouth, bottom)])[0];
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} ≠ ${expected}`);

test('uses the resolved contour and the inclined axis even when the mouth is outside the lens X range', () => {
  const resolved = resolveTrace({
    ...lens,
    roof: [lens.roof[0], { ...lens.roof[1], anchor: { number: 'A', index: 0 } }, lens.roof[2]],
  }, { wells: [{ ...well(point(20, -8), point(20, 40), 'A'), layers: [{ ...point(20, 4), index: 0 }] }] });
  const result = findLensCrossings(resolved, [well(point(6, -8), point(26, 22))])[0];
  assert.equal(result.status, 'intersection');
  const [{ entry, exit }] = result.intervals;
  // Axis y = 1.5x − 17 meets roof y = 16 − 0.6x and base y = 40 − x.
  close(entry.point.x, 33 / 2.1);
  close(entry.point.y, 1.5 * (33 / 2.1) - 17);
  close(exit.point.x, 57 / 2.5);
  close(exit.point.y, 17.2);
  close(entry.depth, (entry.point.y + 8) * 0.5);
  close(exit.depth, 12.6);
});

test('counts passage through a pinch-out if the axis continues into the interior', () => {
  const result = intersect(point(2, 6), point(34, 22));
  assert.equal(result.status, 'intersection');
  const [{ entry, exit }] = result.intervals;
  close(entry.point.x, 10);
  close(entry.point.y, 10);
  close(exit.point.x, 70 / 3);
  close(exit.point.y, 50 / 3);
});

test('isolated vertex contact and travel along the boundary produce no interval', () => {
  for (const [mouth, bottom] of [[point(10, 0), point(10, 30)], [point(0, 0), point(20, 20)]]) {
    const { status, intervals } = intersect(mouth, bottom);
    assert.equal(status, 'touch');
    assert.deepEqual(intervals, []);
  }
});

test('ignores intersections beyond the bottom and clips an interval ending inside at the bottom', () => {
  assert.equal(intersect(point(15, -5), point(15, 4)).status, 'outside');
  const { status, intervals: [crossing] } = intersect(point(15, 8), point(15, 12));
  assert.equal(status, 'intersection');
  assert.deepEqual(crossing, {
    entry: { point: point(15, 8), depth: 0 },
    exit: { point: point(15, 12), depth: 2 },
    startsAtMouth: true,
    endsAtBottom: true,
  });
  const endingOnRoof = intersect(point(15, -5), point(15, 5));
  assert.equal(endingOnRoof.status, 'touch');
});

test('reports no intersection when the lens lies between wells', () => {
  const result = findLensCrossings(lens, [well(point(5, 0), point(5, 25), 'A'), well(point(35, 0), point(35, 25), 'B')]);
  assert.deepEqual(result.map(({ number, status, intervals }) => [number, status, intervals]), [
    ['A', 'outside', []],
    ['B', 'outside', []],
  ]);
});

test('keeps disjoint intervals on a single inclined axis', () => {
  const trace = {
    roof: [point(0, 0), point(5, 0), point(10, 12), point(15, 12), point(20, 20)],
    base: [point(0, 0), point(10, 15), point(15, 20), point(20, 20)],
  };
  const result = findLensCrossings(trace, [well(point(0, 0), point(20, 20))])[0];
  assert.equal(result.status, 'intersection');
  assert.equal(result.intervals.length, 2);
  close(result.intervals[0].entry.point.x, 0);
  close(result.intervals[0].exit.point.x, 60 / 7);
  close(result.intervals[1].entry.point.x, 12);
  close(result.intervals[1].exit.point.x, 20);
});

test('demo lens intersects only the inclined axis of well 7351 on the bundled scan', () => {
  const anchors = JSON.parse(readFileSync(new URL('../../backend/app/sample/geometry-anchors.json', import.meta.url), 'utf8'));
  const axes = anchors.wells.map(({ number, mouth, bottom }) => ({
    ...well(mouth, bottom, number), m_per_px: Number(bottom.text) / (bottom.y - mouth.y),
  }));
  const crossings = findLensCrossings(demoTrace, axes).filter(({ status }) => status !== 'outside');
  assert.deepEqual(crossings.map(({ number, status }) => [number, status]), [['7351', 'intersection']]);
  const [{ entry, exit }] = crossings[0].intervals;
  assert.equal(entry.depth.toFixed(2), '83.08');
  assert.equal(exit.depth.toFixed(2), '87.52');
});

test('keeps scan points with no scale and distinguishes an unavailable axis', () => {
  const axis = well(point(20, -5), point(20, 25), 'A');
  const results = findLensCrossings(lens, [
    { ...axis, m_per_px: 0 },
    { ...axis, number: 'B', bottom: axis.mouth },
  ]);
  assert.equal(results[0].status, 'intersection');
  assert.deepEqual(results[0].intervals[0].entry, { point: point(20, 0), depth: null });
  assert.equal(results[1].status, 'unavailable');
});
