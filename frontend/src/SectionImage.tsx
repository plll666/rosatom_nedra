import { useEffect, useRef, useState, type MouseEvent, type PointerEvent, type ReactNode } from 'react';
import { GeometryOverlay, type FocusTarget, type Geometry, type LayerPlacement, type Point } from './GeometryOverlay';

type Props = { src: string; page: number; projectId: string; zoom: number; failed: () => void; onSaved: () => void;
  geometry: Geometry | null; selected?: string; onHover: (number?: string) => void; scaleControls: ReactNode;
  highlighted?: FocusTarget & { tick: number }; placement?: LayerPlacement; stopPlacement: () => void };

export function SectionImage({ src, page, projectId, zoom, failed, onSaved, geometry, selected,
  onHover, highlighted, placement, stopPlacement, scaleControls }: Props) {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [layerPoint, setLayerPoint] = useState<Point>();
  const [placementError, setPlacementError] = useState('');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const viewer = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const drag = useRef<{ id: number; x: number; y: number; left: number; top: number } | undefined>(undefined);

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
    if (!layerPoint) return;
    const beforeLeave = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener('beforeunload', beforeLeave);
    return () => window.removeEventListener('beforeunload', beforeLeave);
  }, [layerPoint]);

  function startPan(event: PointerEvent<HTMLDivElement>) {
    if (placement || event.button !== 0 || event.pointerType === 'touch' || event.target !== image.current) return;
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

  function place(event: MouseEvent<HTMLImageElement>) {
    if (busy || !size.width || !placement) return;
    const rect = event.currentTarget.getBoundingClientRect();
    setLayerPoint({ x: Math.max(0, Math.min(size.width - 1, Math.floor((event.clientX - rect.left) * size.width / rect.width))),
      y: Math.max(0, Math.min(size.height - 1, Math.floor((event.clientY - rect.top) * size.height / rect.height))) });
    setPlacementError('');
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
    <div className="drawing-tools">{scaleControls}</div>
    {placement ? <div className="layer-placement-tools">
      <strong>Скважина № {placement.number} · подошва слоя {placement.index + 1}</strong>
      <span role="status">{layerPoint ? 'Точка выбрана. Сохраните её или щёлкните в другом месте.' : 'Щёлкните на чертеже в месте подошвы слоя.'}</span>
      {placementError && <span className="missing-text" role="alert">{placementError}</span>}
      <div className="layer-placement-actions"><button type="button" className="primary" disabled={!layerPoint || busy} onClick={() => void saveLayerPoint()}>Сохранить положение</button>
        <button type="button" disabled={busy} onClick={finishPlacement}>Отмена</button></div>
    </div> : status && <div className="layer-placement-tools" role="status">{status}</div>}
    <div className={`viewer${zoom > 1 && !placement ? ' pannable' : ''}`} ref={viewer} tabIndex={0} aria-label="Просмотр чертежа"
      onPointerDown={startPan} onPointerMove={pan} onLostPointerCapture={event => { drag.current = undefined; event.currentTarget.classList.remove('panning'); }}>
      <div className={`image-stage${placement ? ' annotating' : ''}`} style={{ width: `${zoom * 100}%` }}>
        <img ref={image} src={src} alt="Исходный геологический разрез" draggable={false} onError={failed} onClick={place}
          onLoad={event => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })} />
        {!!size.width && layerPoint && <svg aria-hidden="true" viewBox={`0 0 ${size.width} ${size.height}`}>
          <circle cx={layerPoint.x} cy={layerPoint.y} r={size.width / (105 * zoom)} className="pending" />
        </svg>}
        {geometry?.width === size.width && geometry.height === size.height && <GeometryOverlay
          geometry={geometry} zoom={zoom} selected={selected} onHover={onHover} />}
        {!!size.width && highlighted && <FocusOutline key={highlighted.tick} target={highlighted} {...size} zoom={zoom} />}
      </div>
    </div>
  </>;
}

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
