import type { Geometry, Point } from '../GeometryOverlay';

type Box = readonly [number, number, number, number];

export type LayerEvidenceCatalog = {
  sources: Record<string, { title: string; crop: Box; image_url: string }>;
  symbols: readonly {
    group: string;
    title: string;
    aliases?: readonly string[];
    samples: Record<string, { bbox: Box; variant?: string }>;
  }[];
};

type BottomEvidence = { kind: 'manual' | 'calibrated' | 'ocr'; point: Point } | { kind: 'missing'; point: null };

type LithologyEvidence = 'ocr' | 'table' | 'review' | 'missing';

function matchesPosition(point: Point & { index: number }, index: number) {
  return point.index === index && Number.isFinite(point.x) && Number.isFinite(point.y);
}

export function getLayerEvidence(
  geometry: Geometry | null | undefined, wellNumber: string, layerIndex: number, description: string,
) {
  const name = description.trim();
  const manual = geometry?.manual_layers?.[wellNumber]?.find(point => matchesPosition(point, layerIndex));
  const calibrated = geometry?.wells.find(well => well.number === wellNumber)?.layers
    .find(point => matchesPosition(point, layerIndex));
  const bottom: BottomEvidence = manual ? { kind: geometry?.source === 'ocr' ? 'ocr' : 'manual', point: manual }
    : calibrated ? { kind: calibrated.source === 'ocr_boundary' ? 'ocr' : 'calibrated', point: calibrated }
    : { kind: 'missing', point: null };

  const suggestion = geometry?.lithology_suggestions?.[wellNumber]?.find(item => item.index === layerIndex);
  const automatic = Boolean(name) && suggestion?.automatically_filled === true;
  const candidates = [...new Set(suggestion?.names.map(candidate => candidate.trim()).filter(Boolean))];
  const alternatives = automatic ? candidates.filter(candidate => candidate !== name) : candidates;
  const lithology: LithologyEvidence = automatic ? 'ocr' : name ? 'table' : alternatives.length ? 'review' : 'missing';
  return { bottom, lithology, alternatives };
}

export function findLayerHatch(catalog: LayerEvidenceCatalog, description: string, sourceId?: string) {
  const name = description.trim();
  if (!name) return undefined;
  const matches = catalog.symbols.filter(symbol => symbol.group === 'lithology' &&
    (symbol.title === name || symbol.aliases?.includes(name)));
  if (matches.length !== 1) return undefined;
  const samples = Object.entries(matches[0].samples).filter(([id]) => sourceId === undefined || sourceId === id);
  if (samples.length !== 1) return undefined;
  const [id, sample] = samples[0];
  const source = catalog.sources[id];
  // Numbered variants can occupy the same image rectangle.
  if (!source || sample.variant) return undefined;
  return { title: matches[0].title, bbox: sample.bbox, source };
}
