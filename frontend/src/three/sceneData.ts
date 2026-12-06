export type SceneGroup = 'layers' | 'correlations' | 'traces' | 'water' | 'ore' | 'lowOre';
export type SceneSelection = { number: string; layerIndex?: number };

export type SceneInterval = { topElevation: number; bottomElevation: number };
export type SceneLayer = SceneInterval & {
  index: number;
  description: string;
  color: string;
  topDepth: number;
  bottomDepth: number;
  thickness: number;
  lithology: string;
  estimated?: boolean;
};

export type SceneWell = {
  number: string;
  /** Position in the displayed order, without a metric horizontal scale. */
  x: number;
  mouthElevation: number;
  bottomElevation: number | null;
  waterElevation: number | null;
  layers: SceneLayer[];
  ore: SceneInterval | null;
  lowOre: SceneInterval | null;
};

export type SceneModel = {
  wells: SceneWell[];
  correlations: LayerCorrelation[];
  diagnostics: string[];
  needsPageGeometry: boolean;
};

export type LayerCorrelation = {
  leftWell: SceneWell;
  rightWell: SceneWell;
  left: SceneLayer;
  right: SceneLayer;
  status?: 'confirmed' | 'rejected';
};

export type LayerRef = { number: string; index: number; top: number; bottom: number; lithology: string };
export type LinkDecision = { a: LayerRef; b: LayerRef; status: 'confirmed' | 'rejected' };

export function layerRef(well: SceneWell, layer: SceneLayer): LayerRef {
  return { number: well.number, index: layer.index, top: layer.topElevation, bottom: layer.bottomElevation, lithology: layer.lithology };
}

export function refKey(ref: LayerRef) {
  return JSON.stringify([ref.number, ref.index, ref.top, ref.bottom, ref.lithology]);
}

export function linkKey(a: LayerRef, b: LayerRef) {
  return JSON.stringify([refKey(a), refKey(b)].sort());
}

export function updateLink(decisions: LinkDecision[], next: LinkDecision) {
  const key = linkKey(next.a, next.b);
  return [...decisions.filter(item => {
    if (linkKey(item.a, item.b) === key) return false;
    if (next.status !== 'confirmed' || item.status !== 'confirmed') return true;
    const sameWells = [item.a.number, item.b.number].every(number => number === next.a.number || number === next.b.number);
    return !sameWells || ![item.a, item.b].some(ref => refKey(ref) === refKey(next.a) || refKey(ref) === refKey(next.b));
  }), next];
}

export function interpretCorrelations(model: SceneModel, decisions: readonly LinkDecision[]): LayerCorrelation[] {
  const resolved = decisions.flatMap(({ a, b, status }) => {
    const endpoints = [a, b].map(ref => {
      const well = model.wells.find(well => well.number === ref.number);
      const layer = well?.layers.find(layer => refKey(layerRef(well, layer)) === refKey(ref));
      return well && layer ? { well, layer } : null;
    });
    const [first, second] = endpoints;
    if (!first || !second || first.well === second.well) return [];
    const [left, right] = first.well.x < second.well.x ? [first, second] : [second, first];
    return [{ leftWell: left.well, left: left.layer, rightWell: right.well, right: right.layer, status }];
  });
  const overrides = new Set(resolved.map(link => linkKey(layerRef(link.leftWell, link.left), layerRef(link.rightWell, link.right))));
  return [...model.correlations.filter(link => {
    const a = refKey(layerRef(link.leftWell, link.left)), b = refKey(layerRef(link.rightWell, link.right));
    if (overrides.has(linkKey(layerRef(link.leftWell, link.left), layerRef(link.rightWell, link.right)))) return false;
    return !resolved.some(item => item.status === 'confirmed' && item.leftWell === link.leftWell && item.rightWell === link.rightWell &&
      (refKey(layerRef(item.leftWell, item.left)) === a || refKey(layerRef(item.rightWell, item.right)) === b));
  }), ...resolved];
}

type DepthInterval = { top: number | null; bottom: number | null };
type TableWell = {
  number: string;
  mouth_elevation: number | null;
  water_elevation: number | null;
  layers: readonly { bottom_elevation: number | null; description: string }[];
  uranium_001: DepthInterval;
  uranium_below_001: DepthInterval;
};
type WellGeometry = {
  number: string;
  mouth: { x: number; y: number };
  bottom: { y: number };
  m_per_px?: number;
  layers?: readonly { index: number; source?: string; estimated_elevation?: number | null }[];
};
type PageGeometry = { wells: readonly WellGeometry[] };

const rockColors = [
  '#bd9a79', '#9caa85', '#bcab87', '#858d8a', '#b48f82', '#9ba697',
  '#a6a18b', '#a28c78', '#c4b799', '#8f9c9b', '#ad918e', '#afa683',
];
const elevationTolerance = 1e-8;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function rockColor(key: string, colors: Map<string, string>): string {
  if (!key) return '#a9afad';
  const assignedColor = colors.get(key);
  if (assignedColor) return assignedColor;

  const index = colors.size;
  const hue = ((index - rockColors.length) * 137.508) % 360;
  const color = rockColors[index] ?? `hsl(${hue}, 60%, 52%)`;
  colors.set(key, color);
  return color;
}

function correlateLayers(leftWell: SceneWell, rightWell: SceneWell): LayerCorrelation[] {
  const left = leftWell.layers;
  const right = rightWell.layers;
  const columns = right.length + 1;
  const scores = new Float64Array((left.length + 1) * columns);
  const matches = new Uint8Array(scores.length);
  // Match layers from top to bottom. Maximizing shared elevation range keeps
  // repeated lithologies in order and prevents crossing connections.
  for (let i = left.length - 1; i >= 0; i--) {
    for (let j = right.length - 1; j >= 0; j--) {
      const offset = i * columns + j;
      const a = left[i];
      const b = right[j];
      const overlap = Math.min(a.topElevation, b.topElevation) - Math.max(a.bottomElevation, b.bottomElevation);
      const skip = Math.max(scores[offset + columns], scores[offset + 1]);
      const paired = overlap + scores[offset + columns + 1];
      if (a.lithology && a.lithology === b.lithology && overlap > elevationTolerance && paired > skip) {
        scores[offset] = paired;
        matches[offset] = 1;
      } else {
        scores[offset] = skip;
      }
    }
  }

  const correlations: LayerCorrelation[] = [];
  let i = 0;
  let j = 0;
  while (i < left.length && j < right.length) {
    const offset = i * columns + j;
    if (matches[offset]) {
      correlations.push({ leftWell, rightWell, left: left[i++], right: right[j++] });
    } else if (scores[offset + columns] >= scores[offset + 1]) {
      i++;
    } else {
      j++;
    }
  }
  return correlations;
}

function measuredBottom(mouth: number, anchor?: WellGeometry): number | null {
  if (!anchor || !isFiniteNumber(anchor.m_per_px) || anchor.m_per_px <= 0) return null;
  const length = (anchor.bottom.y - anchor.mouth.y) * anchor.m_per_px;
  const bottom = mouth - length;
  return isFiniteNumber(bottom) && bottom < mouth ? bottom : null;
}

function oreInterval(
  interval: DepthInterval,
  mouth: number,
  bottom: number | null,
  report: () => void,
): SceneInterval | null {
  if (interval.top == null && interval.bottom == null) return null;
  if (!isFiniteNumber(interval.top) || !isFiniteNumber(interval.bottom) || interval.top < 0 ||
      interval.bottom <= interval.top ||
      (bottom !== null && interval.bottom > mouth - bottom + elevationTolerance)) {
    report();
    return null;
  }
  const topElevation = mouth - interval.top;
  const bottomElevation = mouth - interval.bottom;
  if (!isFiniteNumber(topElevation) || !isFiniteNumber(bottomElevation) || topElevation <= bottomElevation) {
    report();
    return null;
  }
  return { topElevation, bottomElevation };
}

export function buildSceneModel(
  rows: readonly TableWell[],
  geometry: PageGeometry | null | undefined,
  pageCount: number,
): SceneModel {
  const diagnostics: string[] = [];
  const wells: SceneWell[] = [];
  if (pageCount > 1 && !geometry?.wells.length) {
    for (const row of rows) diagnostics.push(`Скважина № ${row.number}: нет геометрии текущего листа, колонка не показана в 3D.`);
    return { wells, correlations: [], diagnostics, needsPageGeometry: true };
  }

  const rowByNumber = new Map<string, TableWell>();
  const duplicates = new Set<string>();
  for (const row of rows) {
    if (rowByNumber.has(row.number)) duplicates.add(row.number);
    rowByNumber.set(row.number, row);
  }
  for (const number of duplicates) {
    rowByNumber.delete(number);
    diagnostics.push(`Скважина № ${number}: номер повторяется, колонки с этим номером пропущены.`);
  }

  const anchorByNumber = new Map(geometry?.wells.map(anchor => [anchor.number, anchor]));
  const missingGeometry = geometry?.wells.length ? [...rowByNumber.keys()].filter(number => !anchorByNumber.has(number)) : [];
  for (const number of missingGeometry) {
    diagnostics.push(`Скважина № ${number}: нет калибровки устья и забоя на текущем листе, колонка не показана в 3D.`);
  }
  // PDF wells belong to a page only when the page geometry lists them.
  const numbers = geometry?.wells.length ? [...anchorByNumber.keys()] : [...rowByNumber.keys()];
  if (geometry?.wells.length) {
    numbers.sort((a, b) => {
      const ax = anchorByNumber.get(a)?.mouth.x;
      const bx = anchorByNumber.get(b)?.mouth.x;
      return (isFiniteNumber(ax) ? ax : Number.MAX_VALUE) -
        (isFiniteNumber(bx) ? bx : Number.MAX_VALUE);
    });
  }

  const lithologyColors = new Map<string, string>();
  for (const [x, number] of numbers.entries()) {
    const row = rowByNumber.get(number);
    if (!row) continue;
    const mouth = row.mouth_elevation;
    if (!isFiniteNumber(mouth)) {
      diagnostics.push(`Скважина № ${number}: нет корректной отметки устья.`);
      continue;
    }

    const anchor = anchorByNumber.get(number);
    const bottom = measuredBottom(mouth, anchor);
    if (anchor && bottom === null) {
      diagnostics.push(`Скважина № ${number}: не удалось определить отметку забоя.`);
    }

    let water = row.water_elevation;
    if (water != null && (!isFiniteNumber(water) || water > mouth ||
         (bottom !== null && water < bottom - elevationTolerance))) {
      diagnostics.push(`Скважина № ${number}: некорректная отметка воды.`);
      water = null;
    }

    const layers: SceneLayer[] = [];
    const boundaries = row.layers.map((layer, index) => {
      if (layer.bottom_elevation !== null) return layer.bottom_elevation;
      const observed = anchor?.layers?.find(point => point.index === index && point.source === 'ocr_boundary');
      return observed?.estimated_elevation ?? null;
    });
    let deepestRenderedElevation = mouth;
    row.layers.forEach((layer, index) => {
      const topElevation = index === 0 ? mouth : boundaries[index - 1];
      const bottomElevation = boundaries[index];
      if (!isFiniteNumber(topElevation) || !isFiniteNumber(bottomElevation) ||
          topElevation <= bottomElevation || topElevation > deepestRenderedElevation ||
          (bottom !== null && bottomElevation < bottom - elevationTolerance) ||
          !isFiniteNumber(mouth - bottomElevation)) {
        diagnostics.push(`Скважина № ${number}, слой ${index + 1}: неполные или некорректные границы.`);
        return;
      }

      const description = layer.description.trim();
      const lithology = description.normalize('NFKC').replace(/\s+/gu, ' ').toLocaleLowerCase('ru-RU');
      layers.push({
        index,
        description: description || 'Состав не определён',
        lithology,
        color: rockColor(lithology, lithologyColors),
        topElevation,
        bottomElevation,
        topDepth: mouth - topElevation,
        bottomDepth: mouth - bottomElevation,
        thickness: topElevation - bottomElevation,
        ...(layer.bottom_elevation === null || (index > 0 && row.layers[index - 1].bottom_elevation === null) ? { estimated: true } : {}),
      });
      deepestRenderedElevation = bottomElevation;
    });
    if (layers.some(layer => layer.estimated)) {
      diagnostics.push(`Скважина № ${number}: границы без числовых отметок оценены по координатам OCR и калибровке; в таблице и Excel сохранены пропуски.`);
    }

    const ore = oreInterval(row.uranium_001, mouth, bottom, () => {
      diagnostics.push(`Скважина № ${number}: некорректный интервал оруденения верхней категории по легенде.`);
    });
    const lowOre = oreInterval(row.uranium_below_001, mouth, bottom, () => {
      diagnostics.push(`Скважина № ${number}: некорректный интервал оруденения нижней категории по легенде.`);
    });
    wells.push({ number, x, mouthElevation: mouth, bottomElevation: bottom,
      waterElevation: water, layers, ore, lowOre });
  }

  const correlations = geometry?.wells.length && !missingGeometry.length ? wells.flatMap((left, index) => {
    const right = wells[index + 1];
    return right?.x === left.x + 1 ? correlateLayers(left, right) : [];
  }) : [];
  return { wells, correlations, diagnostics, needsPageGeometry: false };
}
