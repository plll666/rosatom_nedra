import type { SectionTrace } from './three/sectionTraces';
import type { ProfileReferenceData } from './three/ProfileReference';

export type Point = { x: number; y: number };
export type FocusTarget = { point: Point; bottom?: Point };
export type LayerPlacement = { number: string; index: number; elevation: number };
export type LayerPosition = Point & { index: number; source?: 'ocr_boundary' | 'calibrated'; estimated_elevation?: number | null };
export type Geometry = { width: number; height: number; source: 'ocr' | 'manual'; manual_layers?: Record<string, LayerPosition[]>;
  auto_traces?: Pick<SectionTrace, 'id' | 'name' | 'roof' | 'base'>[] | null;
  profile_reference?: ProfileReferenceData | null;
  lithology_suggestions?: Record<string, { index: number; names: string[]; automatically_filled?: boolean }[]>; wells: { number: string; mouth: Point; bottom: Point; water: Point | null;
  water_table_point?: Point | null; bottom_depth_m?: number; m_per_px: number; rms_m: number | null; layers: LayerPosition[] }[] };

export function GeometryOverlay({ geometry, zoom, selected, onHover, onLayerSelect, opacity }: { geometry: Geometry; zoom: number;
  selected?: string; onHover: (number?: string) => void; onLayerSelect?: (number: string, index: number) => void; opacity: number }) {
  const unit = geometry.width / (160 * zoom);
  return <svg className="geometry-overlay" viewBox={`0 0 ${geometry.width} ${geometry.height}`} aria-hidden="true" opacity={opacity}>
    {geometry.wells.map(well => {
      const positions = new Map(well.layers.map(layer => [layer.index, layer]));
      for (const layer of geometry.manual_layers?.[well.number] ?? []) positions.set(layer.index, layer);
      return <g key={well.number} className={selected === well.number ? 'current-well' : undefined}>
        <circle cx={well.mouth.x} cy={well.mouth.y} r={unit * .65} className="mouth-point" />
        {well.water && <circle cx={well.water.x} cy={well.water.y} r={unit * .65} className="water-point" />}
        <text x={well.mouth.x + unit * 1.3} y={well.mouth.y + unit} fontSize={unit * 2.2}>{well.number}</text>
        {[...positions.values()].map(layer => <g key={layer.index}>
          <line className="boundary-mark" x1={layer.x - unit * 1.5} x2={layer.x + unit * 1.5} y1={layer.y} y2={layer.y} />
          <line className="boundary-hit" x1={layer.x - unit * 1.8} x2={layer.x + unit * 1.8} y1={layer.y} y2={layer.y}
            onMouseEnter={() => onHover(well.number)} onMouseLeave={() => onHover()}
            onClick={() => onLayerSelect?.(well.number, layer.index)}>
            <title>{well.number} · подошва {layer.index + 1}</title>
          </line>
        </g>)}
      </g>;
    })}
  </svg>;
}
