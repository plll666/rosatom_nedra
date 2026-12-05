export type SceneGroup = 'layers' | 'water' | 'ore' | 'lowOre';
export type SceneSelection = { number: string; layerIndex?: number };

export type SceneInterval = { topElevation: number; bottomElevation: number };
export type SceneLayer = SceneInterval & {
  index: number;
  description: string;
  color: string;
  topDepth: number;
  bottomDepth: number;
  thickness: number;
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
  diagnostics: string[];
  needsPageGeometry: boolean;
};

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

function rockColor(description: string): string {
  if (!description) return '#a9afad';
  const key = description.normalize('NFKC').replace(/\s+/gu, ' ').toLocaleLowerCase('ru-RU');
  let hash = 2166136261;
  for (const letter of key) hash = Math.imul(hash ^ letter.codePointAt(0)!, 16777619);
  return rockColors[(hash >>> 0) % rockColors.length];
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
    return { wells, diagnostics, needsPageGeometry: true };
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

  for (const number of numbers) {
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
    let deepestRenderedElevation = mouth;
    row.layers.forEach((layer, index) => {
      const topElevation = index === 0 ? mouth : row.layers[index - 1].bottom_elevation;
      const bottomElevation = layer.bottom_elevation;
      if (!isFiniteNumber(topElevation) || !isFiniteNumber(bottomElevation) ||
          topElevation <= bottomElevation || topElevation > deepestRenderedElevation ||
          (bottom !== null && bottomElevation < bottom - elevationTolerance) ||
          !isFiniteNumber(mouth - bottomElevation)) {
        diagnostics.push(`Скважина № ${number}, слой ${index + 1}: неполные или некорректные границы.`);
        return;
      }

      const description = layer.description.trim();
      layers.push({
        index,
        description: description || 'Состав не определён',
        color: rockColor(description),
        topElevation,
        bottomElevation,
        topDepth: mouth - topElevation,
        bottomDepth: mouth - bottomElevation,
        thickness: topElevation - bottomElevation,
      });
      deepestRenderedElevation = bottomElevation;
    });

    const ore = oreInterval(row.uranium_001, mouth, bottom, () => {
      diagnostics.push(`Скважина № ${number}: некорректный интервал оруденения ≥ 0,01%.`);
    });
    const lowOre = oreInterval(row.uranium_below_001, mouth, bottom, () => {
      diagnostics.push(`Скважина № ${number}: некорректный интервал оруденения < 0,01%.`);
    });
    wells.push({ number, x: wells.length, mouthElevation: mouth, bottomElevation: bottom,
      waterElevation: water, layers, ore, lowOre });
  }

  return { wells, diagnostics, needsPageGeometry: false };
}
