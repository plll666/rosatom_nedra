import { useEffect, useState } from 'react';
import type { FocusTarget, Geometry } from '../GeometryOverlay';
import { findLayerHatch, getLayerEvidence, type LayerEvidenceCatalog } from './layerEvidenceData';
import './layerEvidence.css';

export type LayerEvidenceProps = {
  geometry: Geometry | null | undefined;
  wellNumber: string;
  layerIndex: number;
  /** Raw table description, before the 3D model substitutes a label for missing lithology. */
  description: string;
  /** Pass only when the lithology legend for this sheet is known. */
  lithologyLegendSourceId?: string;
  drawingUnavailable?: boolean;
  onLocate: (target: FocusTarget) => void;
  onOpenSymbols: () => void;
};

const bottomLabels = {
  manual: 'Ручная привязка',
  ocr: 'Автоматическая привязка к листу',
  calibrated: 'По калибровке',
  missing: 'Нет координат',
};
const lithologyLabels = {
  ocr: 'OCR по штриховке',
  review: 'Требует сверки',
  table: 'Из таблицы, автор неизвестен',
  missing: 'Состав отсутствует',
};

export function LayerEvidence({
  geometry, wellNumber, layerIndex, description, lithologyLegendSourceId, drawingUnavailable, onLocate, onOpenSymbols,
}: LayerEvidenceProps) {
  const { bottom, lithology, alternatives } = getLayerEvidence(geometry, wellNumber, layerIndex, description);
  const [catalog, setCatalog] = useState<LayerEvidenceCatalog>();
  const hasDescription = Boolean(description.trim());

  useEffect(() => {
    if (!hasDescription || catalog) return;
    const controller = new AbortController();
    fetch('/api/legend', { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error('Справочник недоступен');
      return response.json();
    }).then(data => {
      if (!controller.signal.aborted && data?.schema_version === 1) setCatalog(data);
    }).catch(() => {
      // The existing legend dialog reports catalog errors when opened.
    });
    return () => controller.abort();
  }, [hasDescription, catalog]);

  const hatch = catalog && findLayerHatch(catalog, description, lithologyLegendSourceId);
  const point = bottom.point;

  return <section className="layer-evidence" aria-label="Доказательства по слою">
    <dl>
      <div><dt>Точка подошвы</dt><dd>{bottomLabels[bottom.kind]}</dd></div>
      <div><dt>Литология</dt><dd>{lithologyLabels[lithology]}</dd></div>
    </dl>
    {alternatives.length > 0 && <details>
      <summary>Варианты для сверки ({alternatives.length})</summary>
      <ul>{alternatives.map(name => <li key={name}>{name}</li>)}</ul>
    </details>}
    {hatch && <CatalogHatch key={hatch.source.image_url} hatch={hatch} />}
    <div className="layer-evidence-actions">
      <button type="button" className="three-locate" disabled={!point || drawingUnavailable}
        onClick={() => { if (point) onLocate({ point }); }}>На чертеже</button>
      <button type="button" className="three-locate quiet" onClick={onOpenSymbols}>Условные обозначения</button>
    </div>
  </section>;
}

function CatalogHatch({ hatch }: { hatch: NonNullable<ReturnType<typeof findLayerHatch>> }) {
  const [failed, setFailed] = useState(false);
  if (failed) return null;
  const [left, top, right, bottom] = hatch.bbox;
  const [x, y, xEnd, yEnd] = hatch.source.crop;
  const width = right - left;
  const height = bottom - top;
  return <figure className="layer-evidence-hatch">
    <svg viewBox={`${left} ${top} ${width} ${height}`} width={Math.min(48, 28 * width / height)}
      height={Math.min(28, 48 * height / width)} role="img" aria-label={hatch.title}>
      <image href={hatch.source.image_url} x={x} y={y} width={xEnd - x} height={yEnd - y}
        onError={() => setFailed(true)} />
    </svg>
    <figcaption>Образец · {hatch.source.title}</figcaption>
  </figure>;
}
