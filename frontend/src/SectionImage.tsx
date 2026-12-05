import { useEffect, useRef, useState, type MouseEvent, type PointerEvent, type ReactNode } from 'react';
import { GeometryOverlay, type FocusTarget, type Geometry, type LayerPlacement, type Point } from './GeometryOverlay';

type Anchor = Point & { text?: string };
type Boundary = Point & { lithology: string; elevation?: number | null };
type Mark = Point & { label: string; key: string };
const anchors = [['mouth', 'Устье'], ['bottom', 'Забой'], ['water', 'Вода']] as const;
const thresholds = [['below_001', '< 0,01%'], ['at_least_001', '≥ 0,01%']] as const;
type Category = typeof thresholds[number][0];
type Ore = { category: Category; top: Point; bottom: Point };
type Well = { number: string; mouth?: Anchor | null; bottom?: Anchor | null; water?: Anchor | null;
  layers: Boundary[]; ore: Ore[] };
type Annotation = { schema_version: 1; page: number; width: number; height: number; wells: Well[]; reference?: unknown };

type Props = { src: string; page: number; projectId: string; zoom: number; reference: unknown;
  wellNumbers: string[]; failed: () => void; onDirty: (dirty: boolean) => void; onSaved: () => void;
  geometry: Geometry | null; selected?: string; onHover: (number?: string) => void; scaleControls: ReactNode;
  highlighted?: FocusTarget & { tick: number }; onLocate: (target: FocusTarget) => void;
  placement?: LayerPlacement; stopPlacement: () => void };

export function SectionImage({ src, page, projectId, zoom, reference, wellNumbers, failed, onDirty, onSaved,
  geometry, selected, onHover, highlighted, onLocate, placement, stopPlacement, scaleControls }: Props) {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [active, setActive] = useState(false);
  const [saved, setSaved] = useState<Annotation | null>(null);
  const [draft, setDraft] = useState<Annotation | null>(null);
  const [wellNumber, setWellNumber] = useState('');
  const [target, setTarget] = useState('mouth');
  const [label, setLabel] = useState('');
  const [catalog, setCatalog] = useState<string[]>([]);
  const [pending, setPending] = useState<Point>();
  const [layerPoint, setLayerPoint] = useState<Point>();
  const [placementError, setPlacementError] = useState('');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const viewer = useRef<HTMLDivElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const drag = useRef<{ id: number; x: number; y: number; left: number; top: number } | undefined>(undefined);
  const url = `/api/projects/${projectId}/annotation`;
  const chosen = wellNumber.trim();
  const well = draft?.wells.find(item => item.number === chosen);
  const layers = well?.layers ?? [];
  const ore = well?.ore ?? [];
  const dirty = draft !== saved || !!pending || !!layerPoint;
  const displayed = active ? draft : null;
  const [targetKind, targetIndex, targetEdge] = target.split(':');
  const markedPoint = target === 'mouth' || target === 'bottom' || target === 'water' ? well?.[target]
    : targetKind === 'layer' ? layers[Number(targetIndex)]
      : targetKind === 'ore' && (targetEdge === 'top' || targetEdge === 'bottom') ? ore[Number(targetIndex)]?.[targetEdge] : undefined;

  useEffect(() => { onDirty(dirty); return () => onDirty(false); }, [dirty, onDirty]);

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
    if (!dirty) return;
    const beforeLeave = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener('beforeunload', beforeLeave);
    return () => window.removeEventListener('beforeunload', beforeLeave);
  }, [dirty]);

  async function toggle() {
    if (active) {
      if (dirty && !window.confirm('Закрыть разметку без сохранения изменений?')) return;
      setDraft(saved); setPending(undefined); setActive(false); setStatus('');
      return;
    }
    setBusy(true); setStatus('');
    try {
      const response = await fetch(`${url}?page=${page}`);
      if (!response.ok) throw new Error();
      const stored: Annotation | null = await response.json();
      const annotation: Annotation = stored ?? { schema_version: 1, page, ...size, wells: [] };
      setSaved(annotation); setDraft(annotation); setActive(true);
      setWellNumber(annotation.wells[0]?.number ?? wellNumbers[0] ?? '');
      selectTarget('mouth', annotation.wells[0]);
      fetch('/api/lithologies').then(response => response.json()).then(data => setCatalog(data.lithologies)).catch(() => {});
    } catch { setStatus('Не удалось открыть разметку.'); }
    finally { setBusy(false); }
  }

  function changeWell(update: (value: Well) => Well) {
    if (!draft || !chosen) return;
    const next = update(well ?? { number: chosen, layers: [], ore: [] });
    setDraft({ ...draft, wells: well ? draft.wells.map(item => item === well ? next : item) : [...draft.wells, next] });
  }

  function startPan(event: PointerEvent<HTMLDivElement>) {
    if (active || placement || event.button !== 0 || event.pointerType === 'touch' || event.target !== image.current) return;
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

  function selectTarget(value: string, item: Well | null | undefined = well) {
    setTarget(value); setPending(undefined);
    if (value.startsWith('layer:')) setLabel(item?.layers[Number(value.split(':')[1])]?.lithology ?? '');
    else if (value === 'mouth' || value === 'bottom' || value === 'water') setLabel(item?.[value]?.text ?? '');
    else setLabel('');
  }

  function place(event: MouseEvent<HTMLImageElement>) {
    if (busy || !size.width || (!placement && (!active || !draft || !chosen))) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = { x: Math.max(0, Math.min(size.width - 1, Math.floor((event.clientX - rect.left) * size.width / rect.width))),
      y: Math.max(0, Math.min(size.height - 1, Math.floor((event.clientY - rect.top) * size.height / rect.height))) };
    if (placement) {
      setLayerPoint(point); setPlacementError(''); return;
    }
    const [kind, value, edge] = target.split(':');
    if (target === 'mouth' || target === 'bottom' || target === 'water') {
      changeWell(item => ({ ...item, [target]: { ...point, text: label.trim() } }));
    } else if (kind === 'layer') {
      changeWell(item => ({ ...item, layers: value === 'new' ? [...item.layers, { ...point, lithology: label.trim() }]
        : item.layers.map((layer, i) => i === Number(value) ? { ...layer, ...point, lithology: label.trim() } : layer) }));
      if (value === 'new' && layers.length === 17) selectTarget('mouth');
    } else if (kind === 'interval') {
      if (!pending) { setPending(point); return; }
      const [top, bottom] = pending.y <= point.y ? [pending, point] : [point, pending];
      changeWell(item => ({ ...item, ore: [...item.ore, { category: value as Category, top, bottom }] }));
      setPending(undefined);
      if (ore.length === 35) selectTarget('mouth');
    } else if (kind === 'ore') {
      const old = ore[Number(value)];
      if ((edge === 'top' && point.y > old.bottom.y) || (edge === 'bottom' && point.y < old.top.y)) {
        setStatus('Верх интервала должен быть выше низа.'); return;
      }
      changeWell(item => ({ ...item, ore: item.ore.map((interval, i) => i === Number(value) ? { ...interval, [edge]: point } : interval) }));
    }
    setStatus('Есть несохранённые изменения.');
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

  function updateLabel(value: string) {
    setLabel(value);
    if (!well) return;
    if ((target === 'mouth' || target === 'bottom' || target === 'water') && well[target]) {
      const anchor = well[target];
      changeWell(item => ({ ...item, [target]: { ...anchor, text: value } }));
    } else if (target.startsWith('layer:') && target !== 'layer:new') {
      const index = Number(target.split(':')[1]);
      changeWell(item => ({ ...item, layers: item.layers.map((layer, i) => i === index ? { ...layer, lithology: value } : layer) }));
    }
  }

  function remove() {
    const [kind, value] = target.split(':');
    if (kind === 'layer') changeWell(item => ({ ...item, layers: item.layers.filter((_, i) => i !== Number(value)) }));
    else if (kind === 'ore') changeWell(item => ({ ...item, ore: item.ore.filter((_, i) => i !== Number(value)) }));
    else changeWell(item => ({ ...item, [target]: null }));
    selectTarget('mouth'); setLabel(''); setStatus('Есть несохранённые изменения.');
  }

  async function save(snapshot: boolean) {
    if (!draft || pending) return;
    setBusy(true);
    try {
      const response = await fetch(url, { method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(snapshot ? { ...draft, reference } : draft) });
      if (!response.ok) throw new Error();
      const result: Annotation = await response.json();
      setSaved(result); setDraft(result); setStatus(snapshot ? 'Разметка и снимок таблицы сохранены.' : 'Разметка сохранена.');
      onSaved();
    } catch { setStatus('Не удалось сохранить разметку. Проверьте координаты и повторите.'); }
    finally { setBusy(false); }
  }

  function download() {
    if (!saved) return;
    const address = URL.createObjectURL(new Blob([JSON.stringify(saved, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = address;
    link.download = `annotation-${page}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(address), 1000);
  }

  const marks: Mark[] = displayed?.wells.flatMap(item => [
    ...anchors.flatMap(([key, title]) => item[key] ? [{ ...item[key], key: `${item.number}-${key}`, label: `${item.number}: ${title}` }] : []),
    ...item.layers.map((point, i) => ({ ...point, key: `${item.number}-layer-${i}`, label: `${item.number}: подошва ${i + 1}` })),
    ...item.ore.flatMap((entry, i) => [entry.top, entry.bottom].map((point, edge) => ({ ...point,
      key: `${item.number}-ore-${i}-${edge}`, label: `${item.number}: оруднение ${edge ? 'низ' : 'верх'}` }))),
  ]) ?? [];

  return <>
    <div className="drawing-tools">
      {scaleControls}
      <button type="button" className={active ? 'tool-active' : 'quiet'} disabled={!size.width || busy || !!placement} aria-expanded={active} onClick={() => void toggle()}>{active ? 'Закрыть разметку' : 'Разметить лист'}</button>
    </div>
    {placement && <div className="annotation-tools layer-placement-tools">
      <strong>Скважина № {placement.number} · подошва слоя {placement.index + 1}</strong>
      <span role="status">{layerPoint ? 'Точка выбрана. Сохраните её или щёлкните в другом месте.' : 'Щёлкните на чертеже в месте подошвы слоя.'}</span>
      {placementError && <span className="missing-text" role="alert">{placementError}</span>}
      <div className="annotation-actions"><button type="button" className="primary" disabled={!layerPoint || busy} onClick={() => void saveLayerPoint()}>Сохранить положение</button>
        <button type="button" disabled={busy} onClick={finishPlacement}>Отмена</button></div>
    </div>}
    {!placement && (active || status) && <div className="annotation-tools">
      {active && <><div className="annotation-fields">
        <input aria-label="Скважина для разметки" placeholder="Номер скважины" list="marked-wells" value={wellNumber} maxLength={64} disabled={busy}
          onChange={event => { setWellNumber(event.target.value); selectTarget('mouth', draft?.wells.find(item => item.number === event.target.value.trim()) ?? null); }} />
        <datalist id="marked-wells">{[...new Set([...wellNumbers, ...(draft?.wells.map(item => item.number) ?? [])])].map(value => <option key={value} value={value} />)}</datalist>
        <select aria-label="Тип точки" value={target} disabled={busy} onChange={event => selectTarget(event.target.value)}>
          {anchors.map(([key, title]) => <option key={key} value={key}>{title}</option>)}
          {layers.length < 18 && <option value="layer:new">Новая подошва</option>}
          {layers.map((_, i) => <option key={i} value={`layer:${i}`}>Подошва {i + 1}</option>)}
          {ore.length < 36 && thresholds.map(([key, title]) => <option key={key} value={`interval:${key}`}>Новый интервал {title}</option>)}
          {ore.flatMap((_, i) => ['top', 'bottom'].map(edge => <option key={`${i}-${edge}`} value={`ore:${i}:${edge}`}>Интервал {i + 1} · {edge === 'top' ? 'верх' : 'низ'}</option>))}
        </select>
        {!target.startsWith('interval:') && !target.startsWith('ore:') && <input aria-label={target.startsWith('layer:') ? 'Литология точки' : target === 'bottom' ? 'Глубина забоя, м' : 'Текст подписи'}
          placeholder={target.startsWith('layer:') ? 'Литология' : target === 'bottom' ? 'Глубина забоя, м' : 'Текст подписи'} list={target.startsWith('layer:') ? 'annotation-rocks' : undefined}
          value={label} maxLength={target.startsWith('layer:') ? 1000 : 64} disabled={busy} onChange={event => updateLabel(event.target.value)} />}
        <datalist id="annotation-rocks">{catalog.map(value => <option key={value} value={value} />)}</datalist>
        {markedPoint && <button type="button" className="quiet" onClick={() => onLocate({ point: markedPoint })}>Показать точку</button>}
        {well && (target in well && well[target as keyof Well] || /^layer:\d|^ore:/.test(target)) && <button type="button" className="quiet" disabled={busy} onClick={remove}>Удалить отметку</button>}
        </div><div className="annotation-actions">
        <button type="button" className="primary" onClick={() => void save(false)} disabled={busy || !dirty || !!pending}>Сохранить точки</button>
        <button type="button" disabled={busy || !!pending} onClick={() => void save(true)}>Сохранить с эталоном</button>
        <button type="button" disabled={busy || dirty || !saved} onClick={download}>Скачать JSON</button>
        </div></>}
      {(active || status) && <span role="status">{pending ? 'Укажите вторую границу интервала.' : status || `${dirty ? 'Есть несохранённые изменения. ' : ''}Выберите скважину и поставьте точку на листе.`}</span>}
    </div>}
    <div className={`viewer${zoom > 1 && !active && !placement ? ' pannable' : ''}`} ref={viewer} tabIndex={0} aria-label="Просмотр чертежа"
      onPointerDown={startPan} onPointerMove={pan} onLostPointerCapture={event => { drag.current = undefined; event.currentTarget.classList.remove('panning'); }}>
      <div className={`image-stage${active || placement ? ' annotating' : ''}`} style={{ width: `${zoom * 100}%` }}>
        <img ref={image} src={src} alt="Исходный геологический разрез" draggable={false} onError={failed} onClick={place}
          onLoad={event => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })} />
        {!!size.width && (marks.length > 0 || pending || layerPoint) && <svg aria-hidden="true" viewBox={`0 0 ${size.width} ${size.height}`}>
          {marks.map(mark => <circle key={mark.key} cx={mark.x} cy={mark.y} r={size.width / (155 * zoom)}><title>{mark.label}</title></circle>)}
          {pending && <circle cx={pending.x} cy={pending.y} r={size.width / (155 * zoom)} className="pending" />}
          {layerPoint && <circle cx={layerPoint.x} cy={layerPoint.y} r={size.width / (105 * zoom)} className="pending" />}
        </svg>}
        {!active && geometry?.width === size.width && geometry.height === size.height && <GeometryOverlay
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
