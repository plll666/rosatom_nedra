type Point = { x: number; y: number };
export type LayerPosition = Point & { index: number };
export type Geometry = { width: number; height: number; source: 'ocr' | 'manual'; wells: { number: string; mouth: Point; bottom: Point; water: Point | null;
  rms_m: number | null; layers: LayerPosition[] }[] };

export function GeometryOverlay({ geometry, zoom, selected, onHover, highlighted }: { geometry: Geometry; zoom: number;
  selected?: string; onHover: (number?: string) => void; highlighted?: { number: string; index: number; tick: number } }) {
  const unit = geometry.width / (160 * zoom);
  return <svg className="geometry-overlay" viewBox={`0 0 ${geometry.width} ${geometry.height}`} aria-hidden="true">
    {geometry.wells.map(well => <g key={well.number} className={selected === well.number ? 'current-well' : undefined}>
      <circle cx={well.mouth.x} cy={well.mouth.y} r={unit * .65} className="mouth-point" />
      {well.water && <circle cx={well.water.x} cy={well.water.y} r={unit * .65} className="water-point" />}
      <text x={well.mouth.x + unit * 1.3} y={well.mouth.y + unit} fontSize={unit * 2.2}>{well.number}</text>
      {well.layers.map(layer => {
        const focus = highlighted?.number === well.number && highlighted.index === layer.index;
        return <g key={`${layer.index}:${focus ? highlighted.tick : ''}`} className={focus ? 'focus-line' : undefined}>
          <line className="boundary-mark" x1={layer.x - unit * 1.5} x2={layer.x + unit * 1.5} y1={layer.y} y2={layer.y} />
          <line className="boundary-hit" x1={layer.x - unit * 1.8} x2={layer.x + unit * 1.8} y1={layer.y} y2={layer.y}
            onMouseEnter={() => onHover(well.number)} onMouseLeave={() => onHover()}>
            <title>{well.number} · подошва {layer.index + 1}</title>
          </line>
        </g>;
      })}
    </g>)}
  </svg>;
}
