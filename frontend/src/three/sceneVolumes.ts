import type { SceneInterval, SceneWell } from './sceneData';

export type VolumeMesh = { positions: number[]; indices: number[] };

/** A closed section block: elevations are interpolated only between the two observed intervals. */
export function layerVolume(left: SceneInterval, right: SceneInterval, x1: number, x2: number,
                            halfDepth: number, referenceElevation = 0): VolumeMesh | null {
  if (![left.topElevation, left.bottomElevation, right.topElevation, right.bottomElevation,
    x1, x2, halfDepth, referenceElevation].every(Number.isFinite) || x2 <= x1 || halfDepth <= 0 ||
    left.topElevation <= left.bottomElevation || right.topElevation <= right.bottomElevation) return null;
  const lt = left.topElevation - referenceElevation, lb = left.bottomElevation - referenceElevation;
  const rt = right.topElevation - referenceElevation, rb = right.bottomElevation - referenceElevation;
  return {
    positions: [x1, lt, -halfDepth, x2, rt, -halfDepth, x2, rb, -halfDepth, x1, lb, -halfDepth,
      x1, lt, halfDepth, x2, rt, halfDepth, x2, rb, halfDepth, x1, lb, halfDepth],
    indices: [0, 1, 2, 0, 2, 3, 4, 7, 6, 4, 6, 5, 0, 4, 5, 0, 5, 1,
      3, 2, 6, 3, 6, 7, 0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2],
  };
}

export type OreStation = SceneInterval & { number: string; x: number };
export type OreBody = { category: 'ore' | 'lowOre'; stations: OreStation[] };

/** Only propose continuity for overlapping intervals of the same category in adjacent wells. */
export function buildOreBodies(wells: readonly SceneWell[]): OreBody[] {
  const bodies: OreBody[] = [];
  for (const category of ['ore', 'lowOre'] as const) {
    let body: OreBody | undefined;
    for (const well of wells) {
      const interval = well[category];
      if (!interval || ![well.x, interval.topElevation, interval.bottomElevation].every(Number.isFinite) ||
          interval.topElevation <= interval.bottomElevation) {
        body = undefined;
        continue;
      }
      const previous = body?.stations.at(-1);
      if (!previous || well.x !== previous.x + 1 ||
          Math.min(previous.topElevation, interval.topElevation) <= Math.max(previous.bottomElevation, interval.bottomElevation)) {
        body = { category, stations: [] };
        bodies.push(body);
      }
      body!.stations.push({ number: well.number, x: well.x, ...interval });
    }
  }
  return bodies;
}

/** Closed lenticular body with exact measured sections, interpolated interiors and elliptical ends. */
export function oreLensVolume(stations: readonly OreStation[], halfDepth: number,
                              leftExtent: number, rightExtent: number, referenceElevation = 0): (VolumeMesh & { outline: number[] }) | null {
  if (!stations.length || ![halfDepth, leftExtent, rightExtent, referenceElevation].every(Number.isFinite) ||
      halfDepth <= 0 || leftExtent <= 0 || rightExtent <= 0 || stations.some((station, index) =>
        ![station.x, station.topElevation, station.bottomElevation].every(Number.isFinite) ||
        station.topElevation <= station.bottomElevation || (index > 0 && station.x <= stations[index - 1].x))) return null;
  const segments = 32, taperSteps = 16;
  const positions: number[] = [], indices: number[] = [];
  const roof: number[][] = [], base: number[][] = [];
  const first = stations[0], last = stations[stations.length - 1];
  const midpoint = (station: SceneInterval) => (station.topElevation + station.bottomElevation) / 2 - referenceElevation;
  positions.push(first.x - leftExtent, midpoint(first), 0);
  let previousRing: number | undefined;
  function addSection(x: number, interval: SceneInterval, taper = 1) {
    const start = positions.length / 3;
    const center = midpoint(interval), halfHeight = (interval.topElevation - interval.bottomElevation) / 2 * taper;
    roof.push([x, center + halfHeight, 0]);
    base.push([x, center - halfHeight, 0]);
    for (let index = 0; index < segments; index++) {
      const angle = index / segments * Math.PI * 2;
      positions.push(x, center + halfHeight * Math.cos(angle), halfDepth * taper * Math.sin(angle));
      const a = start + index, b = start + (index + 1) % segments;
      if (previousRing === undefined) indices.push(0, b, a);
      else {
        const c = previousRing + index, d = previousRing + (index + 1) % segments;
        indices.push(c, d, a, d, b, a);
      }
    }
    previousRing = start;
  }
  for (let step = 1; step < taperSteps; step++) {
    const angle = step / taperSteps * Math.PI / 2;
    addSection(first.x - leftExtent * Math.cos(angle), first, Math.sin(angle));
  }
  addSection(first.x, first);
  for (const station of stations.slice(1)) addSection(station.x, station);
  for (let step = 1; step < taperSteps; step++) {
    const angle = step / taperSteps * Math.PI / 2;
    addSection(last.x + rightExtent * Math.sin(angle), last, Math.cos(angle));
  }
  const tip = positions.length / 3;
  positions.push(last.x + rightExtent, midpoint(last), 0);
  for (let index = 0; index < segments; index++) {
    indices.push(previousRing! + index, previousRing! + (index + 1) % segments, tip);
  }
  const outline = [[first.x - leftExtent, midpoint(first), 0], ...roof,
    [last.x + rightExtent, midpoint(last), 0], ...base.reverse()].flat();
  return { positions, indices, outline };
}
