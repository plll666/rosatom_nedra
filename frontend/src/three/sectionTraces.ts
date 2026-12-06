import type { Geometry, Point } from '../GeometryOverlay';
import type { SceneWell } from './sceneData';

export type TracePoint = Point & { anchor?: { number: string; index: number } };
export type WellObservation = { number: string; status: 'absent' | 'unknown' };
export type SectionTrace = { id: string; name: string; roof: TracePoint[]; base?: TracePoint[]; observations?: WellObservation[];
  imageProposal?: true };

export function isLens(trace: SectionTrace) {
  const { roof, base } = trace;
  return !!base && roof[0].x === base[0].x && roof[0].y === base[0].y &&
    roof.at(-1)?.x === base.at(-1)?.x && roof.at(-1)?.y === base.at(-1)?.y;
}

export function traceAnchors(geometry: Geometry | null): TracePoint[] {
  return geometry?.wells.flatMap(well => {
    const manual = geometry.manual_layers?.[well.number] ?? [];
    return [{ ...well.mouth, anchor: { number: well.number, index: -1 } },
      ...[...new Set([...well.layers, ...manual].map(item => item.index))].map(index => ({
        ...(manual.find(item => item.index === index) ?? well.layers.find(item => item.index === index)!),
        anchor: { number: well.number, index },
      }))];
  }) ?? [];
}

export function resolveTrace(trace: SectionTrace, geometry: Geometry | null): SectionTrace {
  if (![...trace.roof, ...(trace.base ?? [])].some(point => point.anchor)) return trace;
  const anchors = traceAnchors(geometry);
  const resolve = (points: TracePoint[]) => points.map(point => point.anchor ?
    anchors.find(item => item.anchor?.number === point.anchor?.number && item.anchor?.index === point.anchor?.index) ?? point : point);
  const roof = resolve(trace.roof), base = trace.base && resolve(trace.base);
  const ordered = (points: Point[]) => points.every((point, index) => !index || points[index - 1].x < point.x);
  if (!ordered(roof) || (base && !ordered(base))) return trace;
  if (!base) return { ...trace, roof };
  if (isLens(trace)) return validLens(roof, base) ? { ...trace, roof, base } : trace;
  const clipped = ribbonBounds(roof, base);
  return clipped ? { ...trace, ...clipped } : trace;
}

/** Freeze the displayed contour before its table indexes can acquire new meanings. */
export function detachWellAnchors(trace: SectionTrace, number: string, geometry: Geometry | null): SectionTrace {
  const displayed = resolveTrace(trace, geometry);
  const detach = (points: TracePoint[]) => points.map(point => point.anchor?.number === number
    ? { x: point.x, y: point.y } : point);
  return { ...displayed, roof: detach(displayed.roof), ...(displayed.base ? { base: detach(displayed.base) } : {}) };
}

// Manual trace of the yellow outline on the bundled scan near well 7351.
export const demoTrace: SectionTrace = {
  id: 'demo-7351', name: 'Линза у скважины 7351 · по контуру листа',
  roof: [{ x: 891, y: 1145 }, { x: 914, y: 1140 }, { x: 979, y: 1145 }, { x: 1045, y: 1158 },
    { x: 1107, y: 1171 }, { x: 1135, y: 1186 }],
  base: [{ x: 891, y: 1145 }, { x: 919, y: 1160 }, { x: 980, y: 1181 }, { x: 1048, y: 1193 },
    { x: 1105, y: 1195 }, { x: 1135, y: 1186 }],
};

function yAt(points: Point[], x: number) {
  const index = points.findIndex(point => point.x >= x);
  if (index <= 0) return points[0].y;
  const a = points[index - 1];
  const b = points[index];
  return a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x);
}

export function validLens(roof: Point[], base: Point[]) {
  const xs = new Set([...roof, ...base].map(point => point.x));
  const inner = [...xs].filter(x => x > roof[0].x && x < roof[roof.length - 1].x);
  return inner.length > 0 && inner.every(x => yAt(base, x) > yAt(roof, x));
}

export function ribbonBounds(roof: TracePoint[], base: TracePoint[]) {
  const start = Math.max(roof[0].x, base[0].x);
  const end = Math.min(roof[roof.length - 1].x, base[base.length - 1].x);
  if (end <= start) return null;
  const clip = (points: TracePoint[]) => [
    points.find(point => point.x === start) ?? { x: start, y: yAt(points, start) },
    ...points.filter(point => point.x > start && point.x < end),
    points.find(point => point.x === end) ?? { x: end, y: yAt(points, end) },
  ];
  const top = clip(roof);
  const bottom = clip(base);
  if ([...top, ...bottom].some(({ x }) => yAt(bottom, x) <= yAt(top, x))) return null;
  return { roof: top, base: bottom };
}

export function projectTrace(trace: SectionTrace, geometry: Geometry | null, wells: readonly SceneWell[]) {
  const anchors = wells.flatMap(well => {
    const anchor = geometry?.wells.find(item => item.number === well.number);
    return anchor && Number.isFinite(anchor.m_per_px) && anchor.m_per_px > 0 ? [{ anchor, well }] : [];
  });
  const start = trace.roof[0].x;
  const end = trace.roof[trace.roof.length - 1].x;
  if (anchors.length < 2 || start < anchors[0].anchor.mouth.x || end > anchors[anchors.length - 1].anchor.mouth.x) return null;
  // Both boundaries share vertices at each scan breakpoint and at each intervening well.
  const xs = [...new Set([...trace.roof, ...(trace.base ?? [])].map(point => point.x)
    .concat(anchors.map(item => item.anchor.mouth.x).filter(x => x > start && x < end)))].sort((a, b) => a - b);
  function projectLine(points: Point[]) {
    return xs.flatMap(x => {
      const i = anchors.findIndex(item => item.anchor.mouth.x >= x);
      if (i < 0 || (i === 0 && anchors[0].anchor.mouth.x !== x)) return [];
      const a = anchors[Math.max(0, i - 1)];
      const b = anchors[i];
      const span = b.anchor.mouth.x - a.anchor.mouth.x;
      const t = span > 0 ? (x - a.anchor.mouth.x) / span : 0;
      const y = yAt(points, x);
      const elevation = ({ anchor, well }: typeof a) => well.mouthElevation - (y - anchor.mouth.y) * anchor.m_per_px;
      return [{ x: a.well.x + (b.well.x - a.well.x) * t, y: elevation(a) * (1 - t) + elevation(b) * t }];
    });
  }
  return { trace, roof: projectLine(trace.roof), base: trace.base && projectLine(trace.base) };
}
