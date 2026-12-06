import { useEffect, useRef, useState, type MouseEvent, type PointerEvent, type ReactNode } from 'react';
import { GeometryOverlay, type FocusTarget, type Geometry, type LayerPlacement, type Point } from './GeometryOverlay';
import { ribbonBounds, traceAnchors, validLens, type SectionTrace, type TracePoint, type WellObservation } from './three/sectionTraces';

export type TraceMode = 'lens' | 'ribbon' | 'contact';
export type OverlayLink = { id: string; start: Point; end: Point; confirmed: boolean };
type Vertex = { line: 'roof' | 'base'; index: number };

type Props = { src: string; page: number; projectId: string; zoom: number; failed: () => void; onSaved: () => void;
  geometry: Geometry | null; selected?: string; onHover: (number?: string) => void; scaleControls: ReactNode; showCoordinates?: boolean;
  highlighted?: FocusTarget & { tick: number }; placement?: LayerPlacement; stopPlacement: () => void;
  traces: readonly SectionTrace[]; traceMode?: TraceMode; traceEdit?: SectionTrace; activeTrace?: string;
  overlayLinks: readonly OverlayLink[]; overlayOpacity: number; activeLink?: string;
  onTraceSelect: (trace: SectionTrace) => void; onLinkSelect: (id: string) => void;
  onLayerSelect?: (number: string, index: number) => void;
  onTraceSave: (trace: SectionTrace) => void; stopTrace: () => void };

export function SectionImage({ src, page, projectId, zoom, failed, onSaved, geometry, selected,
  onHover, highlighted, placement, stopPlacement, scaleControls, showCoordinates, traces, traceMode, traceEdit, activeTrace,
  overlayLinks, overlayOpacity, activeLink, onTraceSelect, onLinkSelect, onLayerSelect, onTraceSave, stopTrace }: Props) {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [layerPoint, setLayerPoint] = useState<Point>();
  const [placementError, setPlacementError] = useState('');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [roof, setRoof] = useState<TracePoint[]>(() => traceEdit?.roof ?? []);
  const [base, setBase] = useState<TracePoint[]>(() => (traceMode === 'lens' ? traceEdit?.base?.slice(1, -1) : traceEdit?.base) ?? []);
  const [drawingBase, setDrawingBase] = useState(false);
  const [traceName, setTraceName] = useState(traceEdit?.name ?? '');
  const [traceError, setTraceError] = useState('');
  const [vertex, setVertex] = useState<Vertex>();
  const [snap, setSnap] = useState(false);
  const [observationWell, setObservationWell] = useState('');
  const [observations, setObservations] = useState<WellObservation[]>(traceEdit?.observations ?? []);
  const viewer = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const coordinate = useRef<HTMLSpanElement>(null);
  const drag = useRef<{ id: number; x: number; y: number; left: number; top: number } | undefined>(undefined);
  const moving = useRef<Vertex | undefined>(undefined);

  useEffect(() => {
    const container = viewer.current;
    const raster = image.current;
    if (!highlighted || !container || !raster || !size.width) return;
    const { point, bottom = point } = highlighted;
    const frame = container.getBoundingClientRect();
    const bounds = raster.getBoundingClientRect();
    container.scrollTo({
      left: container.scrollLeft + bounds.left - frame.left + (point.x + bottom.x) / 2 / size.width * bounds.width - container.clientWidth / 2,
      top: container.scrollTop + bounds.top - frame.top + (point.y + bottom.y) / 2 / size.height * bounds.height - container.clientHeight / 2,
    });
  }, [highlighted, size]);

  useEffect(() => {
    if (!layerPoint && !roof.length) return;
    const beforeLeave = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener('beforeunload', beforeLeave);
    return () => window.removeEventListener('beforeunload', beforeLeave);
  }, [layerPoint, roof.length]);

  function startPan(event: PointerEvent<HTMLDivElement>) {
    if (placement || traceMode || event.button !== 0 || event.pointerType === 'touch' || event.target !== image.current) return;
    const container = event.currentTarget;
    if (container.scrollWidth <= container.clientWidth && container.scrollHeight <= container.clientHeight) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY,
      left: container.scrollLeft, top: container.scrollTop };
    container.setPointerCapture(event.pointerId);
    container.classList.add('panning');
    event.preventDefault();
  }

  function pan(event: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    if (!start || start.id !== event.pointerId) return;
    event.currentTarget.scrollTo(start.left + start.x - event.clientX, start.top + start.y - event.clientY);
  }

  function imagePoint(event: { clientX: number; clientY: number }): TracePoint {
    const rect = image.current!.getBoundingClientRect();
    const point = { x: Math.max(0, Math.min(size.width - 1, Math.floor((event.clientX - rect.left) * size.width / rect.width))),
      y: Math.max(0, Math.min(size.height - 1, Math.floor((event.clientY - rect.top) * size.height / rect.height))) };
    if (!snap || !traceMode) return point;
    const radius = 12 * size.width / rect.width;
    const candidates = traceAnchors(geometry).map(pointOnWell => ({
      pointOnWell, distance: Math.hypot(pointOnWell.x - point.x, pointOnWell.y - point.y),
    })).sort((a, b) => a.distance - b.distance);
    return candidates[0]?.distance <= radius ? candidates[0].pointOnWell : point;
  }

  function showPointerX(event: PointerEvent<HTMLDivElement>) {
    if (!coordinate.current || drag.current) return;
    coordinate.current.textContent = String(imagePoint(event).x);
  }

  function allowedPoint(point: Point) {
    const xs = geometry?.wells.map(well => well.mouth.x) ?? [];
    return point.x >= Math.min(...xs) && point.x <= Math.max(...xs);
  }

  function moveVertex(target: Vertex, point: TracePoint) {
    const points = target.line === 'roof' ? roof : base;
    const lensBase = traceMode === 'lens' && target.line === 'base';
    const left = points[target.index - 1] ?? (lensBase ? roof[0] : undefined);
    const right = points[target.index + 1] ?? (lensBase ? roof.at(-1) : undefined);
    const movesTip = traceMode === 'lens' && target.line === 'roof';
    if (!allowedPoint(point) || (left && point.x <= left.x) || (right && point.x >= right.x) ||
      (movesTip && target.index === 0 && base[0] && point.x >= base[0].x) ||
      (movesTip && target.index === roof.length - 1 && base.at(-1) && point.x <= base.at(-1)!.x)) {
      setTraceError('Вершина должна оставаться между соседними точками.'); return false;
    }
    (target.line === 'roof' ? setRoof : setBase)(points.map((value, index) => index === target.index ? point : value));
    setTraceError('');
    return true;
  }

  function place(event: MouseEvent<HTMLImageElement>) {
    if (busy || !size.width || (!placement && !traceMode)) return;
    const point = imagePoint(event);
    if (traceMode) {
      if (vertex) { if (moveVertex(vertex, point)) setVertex(undefined); return; }
      const lensBase = drawingBase && traceMode === 'lens';
      const points = drawingBase ? base : roof;
      const previous = points.at(-1);
      if (!allowedPoint(point) || (!traceEdit && previous && point.x <= previous.x) ||
          points.some(item => item.x === point.x) || (lensBase && (point.x <= roof[0].x || point.x >= roof.at(-1)!.x))) {
        setTraceError(lensBase ? 'Ставьте точки подошвы слева направо, между концами кровли.' :
          'Ставьте точки слева направо, между крайними привязанными скважинами.');
        return;
      }
      (drawingBase ? setBase : setRoof)([...points, point].sort((a, b) => a.x - b.x));
      setTraceError('');
      return;
    }
    setLayerPoint(point);
    setPlacementError('');
  }

  function finishTrace() {
    setRoof([]); setBase([]); setDrawingBase(false); setTraceName(''); setTraceError(''); stopTrace();
    setVertex(undefined); setSnap(false); setObservations([]); setObservationWell('');
  }

  function saveTrace() {
    const boundary = traceMode === 'lens' ? [roof[0], ...base, roof[roof.length - 1]] : undefined;
    const ribbon = traceMode === 'ribbon' ? ribbonBounds(roof, base) : undefined;
    if ((boundary && !validLens(roof, boundary)) || ribbon === null) {
      setTraceError('Подошва должна проходить ниже кровли на общем участке.');
      return;
    }
    const defaultName = traceMode === 'lens' ? 'Линза' : traceMode === 'ribbon' ? 'Лента пласта' : 'Граница пласта';
    try {
      onTraceSave({ id: traceEdit?.id ?? crypto.randomUUID(), name: traceName.trim() || defaultName,
        ...(ribbon ?? { roof, base: boundary }), observations });
      finishTrace();
    } catch (error) {
      setTraceError(error instanceof Error ? error.message : 'Не удалось сохранить разметку.');
    }
  }

  function finishPlacement() {
    setLayerPoint(undefined); setPlacementError(''); stopPlacement();
  }

  async function saveLayerPoint() {
    if (!placement || !layerPoint || busy) return;
    setBusy(true); setPlacementError('');
    try {
      const response = await fetch(`/api/projects/${projectId}/layer-point?page=${page}`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...placement, ...layerPoint }),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(typeof error.detail === 'string' ? error.detail : 'Проверьте точку и повторите сохранение.');
      }
      finishPlacement(); setStatus('Точка сохранена. Нажмите отметку подошвы в таблице, чтобы её показать.'); onSaved();
    } catch (error) {
      setPlacementError(`Не удалось сохранить точку. ${error instanceof Error ? error.message : 'Повторите попытку.'}`);
    } finally { setBusy(false); }
  }

  return <>
    <div className="drawing-tools">{scaleControls}
      {showCoordinates && size.width > 0 && !traceMode && !placement && <span className="drawing-coordinate">
        X указателя <span ref={coordinate}>—</span> px
      </span>}
    </div>
    {traceMode && <div className="layer-placement-tools">
      <strong>{traceEdit ? `Редактирование · ${traceEdit.name}` : traceMode === 'contact' ? 'Граница пласта' : drawingBase ? 'Подошва' : 'Кровля'}</strong>
      <span>{traceEdit ? 'Перетащите вершину или выберите её и щёлкните в новом месте. Крайние вершины линзы общие.' : traceMode === 'lens'
        ? drawingBase ? 'Отметьте подошву слева направо. Концы линзы уже общие.'
          : 'Отметьте кровлю слева направо, от одного края выклинивания до другого.'
        : 'Отметьте видимую линию слева направо.'}</span>
      <label>Название <input value={traceName} maxLength={100} onChange={event => setTraceName(event.currentTarget.value)} /></label>
      <label className="trace-check"><input type="checkbox" checked={snap} onChange={event => setSnap(event.currentTarget.checked)} />
        Привязывать вершины к границам в скважинах</label>
      {traceMode === 'lens' && <details className="lens-observations">
        <summary>Отметки по скважинам ({observations.length})</summary>
        <label>Скважина <select value={observationWell} onChange={event => setObservationWell(event.currentTarget.value)}>
          <option value="">Выберите</option>
          {geometry?.wells.map(well => <option key={well.number} value={well.number}>{well.number}</option>)}
        </select></label>
        {observationWell && <label>Наблюдение <select value={observations.find(item => item.number === observationWell)?.status ?? ''}
          onChange={event => {
            const status = event.currentTarget.value as WellObservation['status'] | '';
            const rest = observations.filter(item => item.number !== observationWell);
            setObservations(status ? [...rest, { number: observationWell, status }] : rest);
          }}>
          <option value="">Без отметки</option><option value="absent">Тело отсутствует</option><option value="unknown">Данных нет</option>
        </select></label>}
      </details>}
      {traceError && <span className="missing-text" role="alert">{traceError}</span>}
      <div className="layer-placement-actions">
        {traceEdit ? <>
          {traceMode !== 'contact' && <button type="button" onClick={() => { setDrawingBase(!drawingBase); setVertex(undefined); }}>
            Добавлять точки: {drawingBase ? 'подошва' : 'кровля'}</button>}
          <button type="button" className="primary" onClick={saveTrace}>Сохранить изменения</button>
        </> : traceMode !== 'contact' && !drawingBase
          ? <button type="button" className="primary" disabled={roof.length < 2}
            onClick={() => { setDrawingBase(true); setTraceError(''); }}>Перейти к подошве</button>
          : <button type="button" className="primary" disabled={drawingBase ? base.length < (traceMode === 'lens' ? 1 : 2) : roof.length < 2}
            onClick={saveTrace}>Сохранить на разрезе</button>}
        {!traceEdit && <button type="button" disabled={!roof.length} onClick={() => {
          if (drawingBase && !base.length) setDrawingBase(false);
          else if (drawingBase) setBase(base.slice(0, -1));
          else setRoof(roof.slice(0, -1));
          setTraceError('');
        }}>Отменить шаг</button>}
        <button type="button" onClick={finishTrace}>Отмена</button>
      </div>
    </div>}
    {placement ? <div className="layer-placement-tools">
      <strong>Скважина № {placement.number} · подошва слоя {placement.index + 1}</strong>
      <span role="status">{layerPoint ? 'Точка выбрана. Сохраните её или щёлкните в другом месте.' : 'Щёлкните на чертеже в месте подошвы слоя.'}</span>
      {placementError && <span className="missing-text" role="alert">{placementError}</span>}
      <div className="layer-placement-actions"><button type="button" className="primary" disabled={!layerPoint || busy} onClick={() => void saveLayerPoint()}>Сохранить положение</button>
        <button type="button" disabled={busy} onClick={finishPlacement}>Отмена</button></div>
    </div> : status && <div className="layer-placement-tools" role="status">{status}</div>}
    <div className={`viewer${zoom > 1 && !placement ? ' pannable' : ''}`} ref={viewer} tabIndex={0} aria-label="Просмотр чертежа"
      onPointerDown={startPan} onPointerMove={pan} onLostPointerCapture={event => { drag.current = undefined; event.currentTarget.classList.remove('panning'); }}>
      <div className={`image-stage${placement || traceMode ? ' annotating' : ''}`} style={{ width: `${zoom * 100}%` }}
        onPointerMove={showCoordinates ? showPointerX : undefined}>
        <img ref={image} src={src} alt="Исходный геологический разрез" draggable={false} onError={failed} onClick={place}
          onLoad={event => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })} />
        {!!size.width && layerPoint && <svg aria-hidden="true" viewBox={`0 0 ${size.width} ${size.height}`}>
          <circle cx={layerPoint.x} cy={layerPoint.y} r={size.width / (105 * zoom)} className="pending" />
        </svg>}
        {!traceMode && overlayOpacity > 0 && geometry?.width === size.width && geometry.height === size.height && <GeometryOverlay
          geometry={geometry} zoom={zoom} selected={selected} onHover={onHover} onLayerSelect={onLayerSelect} opacity={overlayOpacity} />}
        {!!size.width && <svg viewBox={`0 0 ${size.width} ${size.height}`} aria-hidden="true">
          <g opacity={overlayOpacity}>
            {overlayLinks.map(({ id, start, end, confirmed }) => <line key={id}
              x1={start.x} y1={start.y} x2={end.x} y2={end.y} stroke={activeLink === id ? '#034b8c' : confirmed ? '#00766d' : '#38656a'}
              strokeWidth={activeLink === id ? 4 : 2} strokeDasharray={confirmed ? undefined : '5 4'} vectorEffect="non-scaling-stroke"
              className={!traceMode && !placement && overlayOpacity ? 'section-overlay-hit' : undefined} onClick={() => onLinkSelect(id)} />)}
            {traces.filter(trace => trace.id !== traceEdit?.id).map(trace => <g key={trace.id}
              className={trace.imageProposal ? 'image-proposal-outline' : undefined}
              stroke={activeTrace === trace.id ? '#034b8c' : trace.imageProposal ? '#712799' : '#9a6020'}>
              <title>{trace.imageProposal ? `Предложение по изображению · ${trace.name}` : trace.name}</title>
              {trace.base && <polygon points={coordinates([...trace.roof, ...trace.base.slice().reverse()])}
                fill={activeTrace === trace.id ? '#59acd8' : trace.imageProposal ? '#b874d3' : '#e7ac48'}
                fillOpacity={trace.imageProposal ? .22 : .35} stroke="none"
                className={!traceMode && !placement && overlayOpacity ? 'section-overlay-fill' : undefined} onClick={() => onTraceSelect(trace)} />}
              {[trace.roof, trace.base].filter(line => line != null).map((line, index) =>
                <polyline key={index} points={coordinates(line)} fill="none" strokeWidth={activeTrace === trace.id ? 3 : 1.5}
                  strokeDasharray={trace.imageProposal ? '5 3' : undefined} vectorEffect="non-scaling-stroke"
                  className={!traceMode && !placement && overlayOpacity ? 'section-overlay-hit' : undefined} onClick={() => onTraceSelect(trace)} />)}
            </g>)}
          </g>
          <polyline points={coordinates(roof)} fill="none" stroke="#0c575b" strokeWidth="2" vectorEffect="non-scaling-stroke" />
          {(drawingBase || (traceEdit && base.length > 0)) && <polyline points={coordinates(traceMode === 'lens' ? [roof[0], ...base, roof[roof.length - 1]] : base)}
            fill="none" stroke="#bd6517" strokeWidth="2" vectorEffect="non-scaling-stroke" />}
          {(['roof', 'base'] as const).flatMap(line => (line === 'roof' ? roof : base).map((point, index, points) => {
            const radius = size.width / ((traceEdit ? 125 : 330) * zoom);
            // Dense contours need separate targets for adjacent vertices.
            const spacing = Math.min(point.x - (points[index - 1]?.x ?? -Infinity),
              (points[index + 1]?.x ?? Infinity) - point.x);
            return <circle key={`${line}:${index}`} cx={point.x} cy={point.y}
              r={traceEdit ? Math.min(radius, spacing * .45) : radius}
              fill={vertex?.line === line && vertex.index === index ? '#59acd8' : point.anchor ? '#abdec1' : '#fff'}
              stroke="#0c575b" vectorEffect="non-scaling-stroke" className={traceEdit ? 'trace-vertex' : undefined}
              onPointerDown={event => {
                if (!traceEdit || event.button !== 0) return;
                moving.current = { line, index }; setVertex({ line, index });
                event.currentTarget.setPointerCapture(event.pointerId);
              }}
              onPointerMove={event => { if (moving.current) moveVertex(moving.current, imagePoint(event)); }}
              onLostPointerCapture={() => { moving.current = undefined; }} />;
          }))}
        </svg>}
        {!!size.width && highlighted && <FocusOutline key={highlighted.tick} target={highlighted} {...size} zoom={zoom} />}
      </div>
    </div>
  </>;
}

const coordinates = (points: Point[]) => points.map(({ x, y }) => `${x},${y}`).join(' ');

function FocusOutline({ target, width, height, zoom }: { target: FocusTarget; width: number; height: number; zoom: number }) {
  const { point, bottom } = target;
  const radius = width / (62 * zoom);
  const shape = bottom ? (() => {
    const dx = bottom.x - point.x;
    const dy = bottom.y - point.y;
    const length = Math.hypot(dx, dy);
    const angle = Math.atan2(-dx, dy) * 180 / Math.PI;
    return <rect x={-radius} y={-radius} width={radius * 2} height={length + radius * 2} rx={radius}
      transform={`translate(${point.x} ${point.y}) rotate(${angle})`} />;
  })() : <circle cx={point.x} cy={point.y} r={radius} />;
  return <svg className="focus-outline" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
    <g className="focus-halo">{shape}</g>
    <g className="focus-color">{shape}</g>
  </svg>;
}
