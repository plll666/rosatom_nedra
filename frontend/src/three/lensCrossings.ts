import type { Geometry, Point } from '../GeometryOverlay';
import type { SectionTrace } from './sectionTraces';

type WellAxis = Pick<Geometry['wells'][number], 'number' | 'mouth' | 'bottom' | 'm_per_px'>;
type Boundary = readonly Point[];
type WellCrossings = {
  number: string;
  status: 'intersection' | 'touch' | 'outside' | 'unavailable';
  intervals: Crossing[];
};

type CrossingPoint = { point: Point; depth: number | null };
type Crossing = {
  entry: CrossingPoint;
  exit: CrossingPoint;
  startsAtMouth: boolean;
  endsAtBottom: boolean;
};

const pixelTolerance = 1e-7;

function yAt(line: Boundary, x: number) {
  const right = line.findIndex(point => point.x >= x);
  const a = line[right - 1], b = line[right];
  return a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x);
}

function finitePoint(point: Point) {
  return Number.isFinite(point.x) && Number.isFinite(point.y);
}

export function findLensCrossings(trace: Pick<SectionTrace, 'roof' | 'base'>,
  wells: readonly WellAxis[]): WellCrossings[] | null {
  const { roof, base } = trace;
  if (!base || roof.length < 2 || base.length < 2 || [roof, base].some(line =>
    !line.every((point, index) => finitePoint(point) && (!index || line[index - 1].x < point.x)))) return null;
  const left = roof[0], right = roof[roof.length - 1];
  if (base[0].x !== left.x || base[0].y !== left.y ||
      base[base.length - 1].x !== right.x || base[base.length - 1].y !== right.y) return null;

  const position = ({ x, y }: Point) => {
    if (x < left.x || x > right.x) return 'outside';
    if (x === left.x || x === right.x) {
      return Math.abs(y - (x === left.x ? left.y : right.y)) <= pixelTolerance ? 'boundary' : 'outside';
    }
    const belowRoof = y - yAt(roof, x), aboveBase = yAt(base, x) - y;
    if (belowRoof < -pixelTolerance || aboveBase < -pixelTolerance) return 'outside';
    return belowRoof > pixelTolerance && aboveBase > pixelTolerance ? 'inside' : 'boundary';
  };

  return wells.map(({ number, mouth, bottom, m_per_px }) => {
    const intervals: Crossing[] = [];
    if (!finitePoint(mouth) || !finitePoint(bottom) || bottom.y <= mouth.y) {
      return { number, status: 'unavailable', intervals };
    }
    const length = Math.hypot(bottom.x - mouth.x, bottom.y - mouth.y);
    const dx = (bottom.x - mouth.x) / length, dy = (bottom.y - mouth.y) / length;
    const pointAt = (distance: number) => ({
      x: mouth.x + distance * dx,
      y: mouth.y + distance * dy,
    });
    const endpoints = [0, length];
    let touches = position(mouth) === 'boundary' || position(bottom) === 'boundary';
    function addCut(point: Point) {
      const distance = (point.x - mouth.x) * dx + (point.y - mouth.y) * dy;
      if (distance < -pixelTolerance || distance > length + pixelTolerance) return;
      touches = true;
      if (distance > pixelTolerance && distance < length - pixelTolerance) endpoints.push(distance);
    }

    // Every change between inside and outside crosses a boundary. In between
    // consecutive cuts, a midpoint distinguishes interior from a shared edge.
    for (const line of [roof, base]) {
      const distances = line.map(point => dx * (point.y - mouth.y) - dy * (point.x - mouth.x));
      for (const [index, a] of line.entries()) {
        const da = distances[index];
        if (Math.abs(da) <= pixelTolerance) addCut(a);
        const db = distances[index + 1];
        if (da * db < 0) {
          const b = line[index + 1], fraction = da / (da - db);
          addCut({ x: a.x + fraction * (b.x - a.x), y: a.y + fraction * (b.y - a.y) });
        }
      }
    }

    const cuts = endpoints.sort((a, b) => a - b)
      .filter((distance, index, sorted) => index === 0 || distance - sorted[index - 1] > pixelTolerance);
    const ranges: { start: number; end: number }[] = [];
    for (let index = 1; index < cuts.length; index++) {
      const start = cuts[index - 1], end = cuts[index];
      if (position(pointAt((start + end) / 2)) !== 'inside') continue;
      const previous = ranges.at(-1);
      if (previous?.end === start) previous.end = end;
      else ranges.push({ start, end });
    }

    function crossingPoint(distance: number): CrossingPoint {
      const point = distance === 0 ? mouth : distance === length ? bottom : pointAt(distance);
      const depth = (point.y - mouth.y) * m_per_px;
      return { point, depth: m_per_px > 0 && Number.isFinite(depth) ? depth : null };
    }

    for (const { start, end } of ranges) {
      intervals.push({
        entry: crossingPoint(start),
        exit: crossingPoint(end),
        startsAtMouth: start === 0 && position(mouth) === 'inside',
        endsAtBottom: end === length && position(bottom) === 'inside',
      });
    }
    const status = intervals.length ? 'intersection' : touches ? 'touch' : 'outside';
    return { number, status, intervals };
  });
}
