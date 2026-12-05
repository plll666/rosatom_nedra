import { useEffect, useRef, useState, type DragEvent, type FormEvent, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { Brand, Footer } from './Brand';
import { Legend } from './Legend';
import { SectionImage } from './SectionImage';
import type { FocusTarget, Geometry, LayerPlacement } from './GeometryOverlay';
import './style.css';

type Interval = { top: number | null; bottom: number | null };
type Layer = { bottom_elevation: number | null; description: string };
type Well = { number: string; mouth_elevation: number | null; water_elevation: number | null;
  layers: Layer[]; uranium_001: Interval; uranium_below_001: Interval };
type Table = { boreholes: Well[] };
type WellField = 'number' | 'mouth' | 'water' | 'layerCount';
type Project = { id: string; file_name: string; image_url: string; page_count: number; demo: boolean; table: Table };
const emptyInterval = () => ({ top: null, bottom: null });
const number = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const meters = (value: number | null) => value === null ? '—' : number.format(value);
const hasBounds = (interval: Interval) => interval.top !== null || interval.bottom !== null;
const needsReview = (well: Well) => well.mouth_elevation === null || well.water_elevation === null || !well.layers.length
  || well.layers.some(layer => layer.bottom_elevation === null || !layer.description.trim())
  || [well.uranium_001, well.uranium_below_001].some(interval => (interval.top === null) !== (interval.bottom === null));

function Missing({ field }: { field: string }) {
  return <span className="missing-value" aria-label={`Заполните: ${field}`} title={`Заполните: ${field}`}>Заполните</span>;
}

const paths = {
  upload: 'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5', download: 'M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4',
  image: 'M3 4h18v16H3zM3 17l5-5 4 4 3-3 6 5M15 8h.01', grid: 'M3 4h18v16H3zM3 9h18M3 14h18M9 4v16',
  plus: 'M12 5v14M5 12h14', minus: 'M5 12h14', fit: 'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5',
  scan: 'M8 4H4v4m12-4h4v4M4 16v4h4m8 0h4v-4M7 12h10', arrow: 'm9 6 6 6-6 6',
  check: 'm5 12 4 4L19 6', close: 'm6 6 12 12M18 6 6 18',
};
function Icon({ name }: { name: keyof typeof paths }) {
  return <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]} /></svg>;
}

class RequestError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new RequestError(typeof error.detail === 'string' ? error.detail : 'Не удалось выполнить запрос. Проверьте введённые данные.', response.status);
  }
  return response.json();
}

function App() {
  const [project, setProject] = useState<Project>();
  const [page, setPage] = useState(1);
  const [zoom, setZoom] = useState(1);
  const [imageFailed, setImageFailed] = useState(false);
  const [annotationDirty, setAnnotationDirty] = useState(false);
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [annotationVersion, setAnnotationVersion] = useState(0);
  const [hoveredWell, setHoveredWell] = useState<string>();
  const [highlighted, setHighlighted] = useState<FocusTarget & { tick: number }>();
  const focusSequence = useRef(0);
  const [selection, setSelection] = useState(0);
  const [editing, setEditing] = useState<Well>();
  const [placement, setPlacement] = useState<LayerPlacement>();
  const [showLegend, setShowLegend] = useState(false);
  const [busy, setBusy] = useState('');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [conflict, setConflict] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const rows = project?.table.boreholes ?? [];
  const hasMissing = rows.some(needsReview);
  const selected = rows[selection];
  const selectedGeometry = geometry?.wells.find(well => well.number === selected?.number);
  const waterDepth = selectedGeometry?.water && selectedGeometry.rms_m != null
    ? (selectedGeometry.water.y - selectedGeometry.mouth.y) * selectedGeometry.m_per_px : null;
  const imageUrl = page === 1 ? project?.image_url : `/api/projects/${project?.id}/pages/${page}`;

  function showProject(next: Project) {
    setProject(next); setPage(1); setZoom(next.demo ? 1.5 : 1); setSelection(0); setImageFailed(false); setPlacement(undefined);
  }

  useEffect(() => {
    setGeometry(null); setHoveredWell(undefined); setHighlighted(undefined);
    if (!project) return;
    const controller = new AbortController();
    request<Geometry | null>(`/api/projects/${project.id}/geometry?page=${page}`, { signal: controller.signal })
      .then(setGeometry).catch(() => {});
    return () => controller.abort();
  }, [project, page, annotationVersion]);

  useEffect(() => {
    if (!highlighted) return;
    const timer = window.setTimeout(() => setHighlighted(undefined), 2600);
    return () => window.clearTimeout(timer);
  }, [highlighted]);

  function locate(target: FocusTarget) {
    if (!target.bottom) setZoom(value => Math.max(value, 2.25));
    setHighlighted({ ...target, tick: ++focusSequence.current });
  }

  function selectWell(index: number) {
    if (placement) return;
    setSelection(index);
    const position = geometry?.wells.find(well => well.number === rows[index].number);
    if (position) locate({ point: position.mouth, bottom: position.bottom });
    else setHighlighted(undefined);
  }

  async function run(label: string, action: () => Promise<void>) {
    setBusy(label); setError(''); setNotice(''); setConflict(false);
    try { await action(); } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Ошибка запроса');
      setConflict(problem instanceof RequestError && problem.status === 409);
    }
    finally { setBusy(''); }
  }

  function upload(file?: File) {
    if (!file || busy || annotationDirty || placement || editing) return;
    void run('Загрузка файла…', async () => {
      const body = new FormData(); body.append('file', file);
      showProject(await request<Project>('/api/projects', { method: 'POST', body }));
      setNotice('Файл открыт. Запустите поиск скважин или заполните таблицу вручную.');
    });
  }

  function dropDrawing(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    upload(event.dataTransfer.files[0]);
  }

  function openSample() {
    void run('Открываем пример…', async () => showProject(await request<Project>('/api/sample', { method: 'POST' })));
  }

  function process() {
    if (!project) return;
    void run('Читаем подписи скважин…', async () => {
      const result = await request<{ table: Table; logs: { text: string }[] }>(`/api/projects/${project.id}/process?page=${page}`, { method: 'POST' });
      setProject({ ...project, table: result.table }); setSelection(0);
      setNotice(result.logs.map(log => log.text).join(' '));
    });
  }

  function saveWell(well: Well | null, layerSources?: (number | null)[]) {
    if (!project || !editing) return;
    void run('Сохраняем таблицу…', async () => {
      const result = await request<Project>(`/api/projects/${project.id}/wells/${editIndex}`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ previous: rows[editIndex] ?? null, well, layer_sources: layerSources }),
      });
      setProject(result); setSelection(well ? editIndex : Math.max(0, editIndex - 1)); setEditing(undefined); setNotice('Таблица сохранена.');
    });
  }

  function download() {
    if (!project) return;
    void run('Готовим Excel…', async () => {
      const endpoint = `/api/projects/${project.id}/export`;
      const response = await fetch(endpoint, { method: 'POST' });
      if (!response.ok) throw new Error('Не удалось подготовить Excel.');
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement('a'); link.href = url;
      link.download = `${project.file_name.replace(/\.[^.]+$/, '')}.xlsx`;
      document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 15000);
      setNotice(hasMissing ? 'Excel выгружен. Пропуски отмечены на листах Sheet1 и «Проверка».' : 'Таблица Excel выгружена.');
    });
  }

  const [editIndex, setEditIndex] = useState(0);
  const [editField, setEditField] = useState<WellField>('number');
  function edit(index: number, field: WellField = 'number') {
    setEditIndex(index); setError(''); setConflict(false);
    setEditField(field);
    if (rows[index]) {
      setSelection(index);
      const position = imageFailed ? undefined : geometry?.wells.find(well => well.number === rows[index].number);
      const point = field === 'water' ? position?.water : field === 'mouth' ? position?.mouth : undefined;
      if (point) locate({ point });
      else if (position) locate({ point: position.mouth, bottom: position.bottom });
      else setHighlighted(undefined);
    }
    setEditing(rows[index] ?? { number: '', mouth_elevation: null, water_elevation: null, layers: [],
      uranium_001: emptyInterval(), uranium_below_001: emptyInterval() });
  }

  function editCell(index: number, field: WellField, label: string, value: ReactNode) {
    return <button type="button" className="well-cell-edit" disabled={!!busy || !!placement}
      aria-label={`Изменить ${label} скважины № ${rows[index].number}`} title={`Изменить ${label}`}
      onClick={event => { event.stopPropagation(); edit(index, field); }}>{value}</button>;
  }

  function refreshEditedTable() {
    if (!project || !window.confirm('Загрузить свежую таблицу? Несохранённые правки в форме будут сброшены.')) return;
    void run('Обновляем таблицу…', async () => {
      const latest = await request<Project>(`/api/projects/${project.id}`);
      setProject(latest); setEditing(undefined);
      setSelection(Math.max(0, Math.min(editIndex, latest.table.boreholes.length - 1)));
      setNotice('Таблица обновлена. Откройте нужную скважину для правки.');
    });
  }

  const fileActions = <div className="actions">
    <button className="primary" disabled={!!busy || annotationDirty || !!placement || !!editing} onClick={() => fileInput.current?.click()}><Icon name="upload" />Загрузить рисунок</button>
    <button className="quiet" disabled={!!busy || annotationDirty || !!placement || !!editing} onClick={openSample}>Открыть пример</button>
  </div>;

  return <>
    <header><div className="wrap header-row">
      <Brand />
    </div></header>
    <main className="wrap">
      <div className="document-bar">
        <div className="document-title"><h1>Геологические разрезы</h1></div>
        {project && fileActions}
        <input ref={fileInput} type="file" aria-label="Выбрать изображение" accept=".jpg,.jpeg,.png,.tif,.tiff,.bmp,.pdf" hidden onChange={event => { upload(event.target.files?.[0]); event.target.value = ''; }} />
      </div>
      {!project ? <section className="open-drawing" aria-label="Загрузка разреза" onDragOver={event => event.preventDefault()} onDrop={dropDrawing}>
        <p>Выберите файл на компьютере или перетащите его сюда.</p>
        {fileActions}
        <small>JPG, PNG, TIFF, BMP, PDF</small>
      </section> : <div className={`workspace${editing ? ' editing-workspace' : ''}`}>
        <section className="panel drawing" onDragOver={event => event.preventDefault()} onDrop={dropDrawing}>
          <div className="panel-head drawing-head"><Icon name="image" /><div className="drawing-title"><h2 title={project.file_name}>{project.file_name}</h2>
            {project.demo && <span>Учебный пример</span>}</div>
            <button className="quiet legend-button" type="button" onClick={() => setShowLegend(true)}>Условные обозначения</button>
          </div>
          {imageUrl && !imageFailed ? <SectionImage key={`${project.id}:${page}`} src={imageUrl} page={page} projectId={project.id}
            zoom={zoom} reference={project.table} wellNumbers={rows.map(well => well.number)} failed={() => { setImageFailed(true); setPlacement(undefined); }} onDirty={setAnnotationDirty}
            onSaved={() => setAnnotationVersion(value => value + 1)} geometry={geometry} selected={hoveredWell ?? selected?.number}
            placement={placement} stopPlacement={() => setPlacement(undefined)}
            onHover={setHoveredWell} highlighted={highlighted} onLocate={locate} scaleControls={<div className="zoom" role="group" aria-label="Масштаб чертежа">
              <button title="Уменьшить" aria-label="Уменьшить" disabled={zoom <= 1} onClick={() => setZoom(Math.max(1, zoom / 1.5))}><Icon name="minus" /></button>
              <button title="По ширине панели" aria-label="По ширине панели" onClick={() => setZoom(1)}><Icon name="fit" /><span>{zoom === 1 ? 'По ширине' : `${Math.round(zoom * 100)}%`}</span></button>
              <button title="Увеличить" aria-label="Увеличить" disabled={zoom >= 6} onClick={() => setZoom(Math.min(6, zoom * 1.5))}><Icon name="plus" /></button>
            </div>} /> :
             <div className="viewer"><div className="empty"><Icon name="image" /><strong>Не удалось открыть страницу</strong><p>Попробуйте выбрать другую страницу или загрузить файл заново.</p></div></div>}
           <div className="panel-foot"><span>Исходный лист</span>{project.page_count > 1 && <div className="pager">
            <button disabled={page === 1 || !!busy || annotationDirty || !!placement} onClick={() => { setPage(page - 1); setImageFailed(false); }} aria-label="Предыдущая страница">‹</button>
            <span>Страница {page} из {project.page_count}</span>
            <button disabled={page === project.page_count || !!busy || annotationDirty || !!placement} onClick={() => { setPage(page + 1); setImageFailed(false); }} aria-label="Следующая страница">›</button>
          </div>}</div>
        </section>
        <section className="panel data-panel">
          {editing ? <Editor well={editing} initialField={editField} isNew={editIndex === rows.length}
            otherNumbers={rows.filter((_, i) => i !== editIndex).map(row => row.number)}
            geometry={imageFailed ? null : geometry} onLocate={locate}
            busy={!!busy} error={error} refresh={conflict ? refreshEditedTable : undefined}
            close={() => { setEditing(undefined); setError(''); }} save={saveWell} remove={() => saveWell(null)} /> : <>
          <div className="panel-head"><h2>Скважины <small className="well-count">{rows.length}</small></h2>
            <button className="quiet" aria-label="Добавить скважину" title="Добавить скважину" onClick={() => edit(rows.length)} disabled={!!busy || !!placement}><Icon name="plus" />Добавить</button>
          </div>
          {rows.length ? <>
            {hasMissing && <p className="table-warning">Заполните выделенные значения по чертежу.</p>}
            <div className="table-scroll"><table><thead><tr><th>Скважина</th><th>Устье, м</th><th>Вода, м</th><th>Слоёв</th></tr></thead><tbody>
              {rows.map((well, index) => <tr key={index} className={hoveredWell === well.number ? 'hovered-well' : selection === index ? 'selected' : ''} onClick={() => selectWell(index)}>
                <th scope="row"><div className="well-cell-actions">
                  {editCell(index, 'number', 'номер', well.number)}
                  {needsReview(well) && <span className="review-mark" aria-label="Есть пропуски" title="Есть пропуски">!</span>}
                  <button type="button" className="show-well" disabled={!!placement}
                    aria-label={`Показать скважину № ${well.number} на чертеже`} title="Показать на чертеже"><Icon name="fit" /></button>
                </div>
                </th>
                <td>{editCell(index, 'mouth', 'отметку устья', well.mouth_elevation === null ? <Missing field="отметка устья" /> : meters(well.mouth_elevation))}</td>
                <td>{editCell(index, 'water', 'отметку воды', well.water_elevation === null ? <Missing field="отметка уровня воды" /> : meters(well.water_elevation))}</td>
                <td>{editCell(index, 'layerCount', 'количество слоёв', well.layers.length || <Missing field="данные о слоях" />)}</td>
              </tr>)}
            </tbody></table></div>
            {selected && <section className="layers" aria-label={`Скважина № ${selected.number}`}><div className="selected-head"><h3>Скважина № {selected.number}</h3><button className="quiet" disabled={!!busy || !!placement} onClick={() => edit(selection)}>Редактировать скважину</button></div>
              <div className="layers-body">
                {selectedGeometry ? <>
                  <div className="anchor-links" aria-label="Показать якорь на чертеже">
                    <button type="button" className="layer-link" disabled={!!placement || imageFailed} onClick={() => locate({ point: selectedGeometry.mouth })}>Устье</button>
                    <button type="button" className="layer-link" disabled={!!placement || imageFailed} onClick={() => locate({ point: selectedGeometry.bottom })}>
                      {selectedGeometry.bottom_depth_m == null ? 'Забой' : `Забой: ${meters(selectedGeometry.bottom_depth_m)} м от устья`}
                    </button>
                    {selectedGeometry.water && <button type="button" className="layer-link" disabled={!!placement || imageFailed} onClick={() => {
                      if (selectedGeometry.water) locate({ point: selectedGeometry.water });
                    }}>Вода по листу</button>}
                    {selectedGeometry.water_table_point && <button type="button" className="layer-link" disabled={!!placement || imageFailed} onClick={() => {
                      if (selectedGeometry.water_table_point) locate({ point: selectedGeometry.water_table_point });
                    }}>Вода по таблице</button>}
                  </div>
                  <p className={selectedGeometry.rms_m != null && selectedGeometry.rms_m > .5 ? 'geometry-warning' : undefined}>
                  {geometry?.source === 'ocr' ? 'Якоря предложены OCR. ' : ''}
                  {selectedGeometry.rms_m == null ? 'Масштаб не проверен по воде.' : `Расхождение по воде: ${meters(selectedGeometry.rms_m)} м.`}
                  {selectedGeometry.rms_m != null && selectedGeometry.rms_m > .5 && <> Допуск 0,5 м превышен.
                    {waterDepth != null && selected.mouth_elevation != null && selected.water_elevation != null && <><br />Глубина по листу: {meters(waterDepth)} м; по таблице: {meters(selected.mouth_elevation - selected.water_elevation)} м.</>}</>}
                  </p>
                </> : <p>Геометрия недоступна. Поставьте устье и забой через «Разметить лист».</p>}
                {selected.layers.length ? <table><thead><tr><th>№</th><th>Подошва, м</th><th>Литология</th></tr></thead><tbody>{selected.layers.map((layer, index) => {
                  const position = geometry?.manual_layers?.[selected.number]?.find(item => item.index === index)
                    ?? selectedGeometry?.layers.find(item => item.index === index);
                  const elevation = layer.bottom_elevation;
                  const value = meters(elevation);
                  return <tr key={index}><td>{index + 1}</td><td>{elevation === null ? <Missing field={`подошва слоя ${index + 1}`} /> : <>
                    {position && !imageFailed ? <button className="layer-link" disabled={!!placement} onClick={() => locate({ point: position })}
                      aria-label={`Показать подошву ${index + 1}: ${value} м`}>{value}</button> : value}
                    {!imageFailed && <button className="layer-link layer-placement-link" disabled={!!placement || !!busy || annotationDirty}
                      aria-label={`${position ? 'Уточнить' : 'Указать'} подошву слоя ${index + 1} на чертеже`}
                      onClick={() => { setHighlighted(undefined); setPlacement({ number: selected.number, index, elevation }); }}>
                      {position ? 'Уточнить точку' : 'Указать на чертеже'}
                    </button>}
                  </>}</td>
                    <td>{layer.description.trim() ? layer.description : <Missing field={`литология слоя ${index + 1}`} />}</td></tr>;
                 })}</tbody></table> : <p className="missing-text">Добавьте слой и заполните отметку подошвы и литологию.</p>}
                 <div className="intervals">{([['≥ 0,01%', selected.uranium_001], ['< 0,01%', selected.uranium_below_001]] as const).map(([label, interval]) => <div key={label}>
                   Оруднение {label}: {!hasBounds(interval) ? <b>—</b> : <b>
                     {interval.top === null ? <Missing field={`верхняя граница оруднения ${label}`} /> : meters(interval.top)}
                     {' — '}{interval.bottom === null ? <Missing field={`нижняя граница оруднения ${label}`} /> : meters(interval.bottom)} м от устья
                   </b>}
                 </div>)}</div>
               </div></section>}
          </> : <div className="empty table-empty"><strong>Таблица пока пуста</strong><p>Можно найти подписи на листе или добавить скважину вручную.</p>
            {!project.demo && <button className="primary" disabled={!!busy || imageFailed} onClick={process}><Icon name="scan" />Найти скважины</button>}</div>}
          <div className="panel-foot data-foot"><span>Отметки в метрах</span><button className="export" onClick={download} disabled={!rows.length || !!busy}><Icon name="download" />Скачать XLSX</button></div>
          </>}
        </section>
       </div>}
      <div className={error && !editing ? 'status error' : 'status'} role="status">{busy || (!editing && error) || notice}</div>
    </main>
    <Footer />
    {showLegend && <Legend close={() => setShowLegend(false)} />}
  </>;
}

function Editor({ well, initialField, isNew, otherNumbers, geometry, onLocate, busy, error, refresh, close, save, remove }: { well: Well; initialField: WellField; isNew: boolean; otherNumbers: string[]; busy: boolean;
  geometry: Geometry | null; onLocate: (target: FocusTarget) => void;
  error: string; refresh?: () => void; close: () => void; save: (well: Well, layerSources: (number | null)[]) => void; remove: () => void }) {
  const form = useRef<HTMLFormElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const [layerIds, setLayerIds] = useState(() => well.layers.map((_, index) => index));
  const nextLayerId = useRef(well.layers.length);
  const count = layerIds.length;
  const [lithologies, setLithologies] = useState<string[]>([]);
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const position = geometry?.wells.find(item => item.number === well.number);
  const manualLayers = geometry?.manual_layers?.[well.number];
  useEffect(() => {
    const field = form.current?.querySelector<HTMLInputElement | HTMLSelectElement>(`[name="${initialField}"]`);
    if (window.matchMedia('(max-width: 620px)').matches) {
      form.current?.closest('.workspace')?.scrollIntoView({ block: 'start' });
    }
    // Avoid opening a touch keyboard before the operator has inspected the drawing.
    if (!window.matchMedia('(pointer: coarse)').matches) field?.focus({ preventScroll: true });
    if (field && body.current && field.getBoundingClientRect().bottom > body.current.getBoundingClientRect().bottom) {
      body.current.scrollTop += field.getBoundingClientRect().top - body.current.getBoundingClientRect().top - 12;
    }
  }, [initialField]);

  useEffect(() => {
    const controller = new AbortController();
    request<{ lithologies: string[] }>('/api/lithologies', { signal: controller.signal })
      .then(data => setLithologies(data.lithologies)).catch(() => {});
    return () => controller.abort();
  }, []);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const text = (key: string) => String(data.get(key) ?? '').trim();
    const issues: Record<string, string> = {};
    const required = (key: string, message: string) => { if (!text(key)) issues[key] = message; };
    const numeric = (key: string) => {
      const value = text(key);
      if (!value) return null;
      const parsed = Number(value.replace(',', '.'));
      if (!/^-?\d+(?:[.,]\d+)?(?:e[+-]?\d+)?$/i.test(value) || !Number.isFinite(parsed)) {
        issues[key] = 'Введите число, например 1234,50.';
      }
      return parsed;
    };
    const interval = (topKey: string, bottomKey: string) => {
      const top = numeric(topKey), bottom = numeric(bottomKey);
      if ((top === null) !== (bottom === null)) issues[top === null ? topKey : bottomKey] = 'Укажите обе границы интервала.';
      if (top !== null && top < 0) issues[topKey] = 'Глубина не может быть отрицательной.';
      if (bottom !== null && bottom < (top ?? 0)) issues[bottomKey] = 'Нижняя глубина должна быть не меньше верхней.';
      return { top, bottom };
    };
    required('number', 'Введите номер скважины.');
    required('mouth', 'Укажите абсолютную отметку устья.');
    if (otherNumbers.includes(text('number'))) issues.number = 'Скважина с этим номером уже есть в таблице.';
    const next = { number: text('number'), mouth_elevation: numeric('mouth'), water_elevation: numeric('water'),
      layers: layerIds.map(id => {
        required(`height${id}`, 'Укажите отметку подошвы.');
        required(`rock${id}`, 'Введите описание породы.');
        return { bottom_elevation: numeric(`height${id}`), description: text(`rock${id}`) };
      }),
      uranium_001: interval('top', 'bottom'), uranium_below_001: interval('lowTop', 'lowBottom') };
    setFieldErrors(issues);
    const first = Object.keys(issues)[0];
    if (first) {
      (event.currentTarget.elements.namedItem(first) as HTMLInputElement | null)?.focus();
      return;
    }
    const removedIntervals = ([['≥ 0,01%', 'uranium_001'], ['< 0,01%', 'uranium_below_001']] as const)
      .filter(([, key]) => hasBounds(well[key]) && !hasBounds(next[key])).map(([label]) => label);
    if (removedIntervals.length && !window.confirm(`Заполните границы или подтвердите удаление интервала: ${removedIntervals.join('; ')}.`)) return;
    const removedLayers = well.layers.flatMap((_, index) => layerIds.includes(index) ? [] : [index + 1]);
    if (removedLayers.length && !window.confirm(`Удалить слои из исходной таблицы (№ ${removedLayers.join(', ')}) и сохранить изменения?`)) return;
    if (!isNew && next.number !== well.number && !window.confirm('Номер скважины изменится. Привязки на чертеже сохранены под старым номером; их потребуется указать для нового номера. Продолжить?')) return;
    save(next, layerIds.map(id => id < well.layers.length ? id : null));
  }
  const initial = (value?: number | string | null) => String(value ?? '');
  const current = (key: string, value?: number | string | null) => inputs[key] ?? initial(value);
  function field(label: string, key: string, value?: number | string | null, options: { expected?: boolean; text?: boolean; required?: boolean } = {}): ReactNode {
    const draft = current(key, value);
    const issue = fieldErrors[key] || ((options.expected ?? true) && !draft.trim() ? 'Заполните по чертежу' : '');
    return <label>{label}<input name={key} value={draft} readOnly={busy} onChange={event => {
      setInputs({ ...inputs, [key]: event.target.value });
      setFieldErrors({});
    }} required={options.required} aria-invalid={!!issue || undefined} aria-describedby={issue ? `missing-${key}` : undefined}
      inputMode={options.text ? undefined : 'decimal'}
      list={key.startsWith('rock') ? 'lithologies' : undefined} maxLength={key === 'number' ? 64 : options.text ? 1000 : undefined} />
      {issue && <small className="missing-text" id={`missing-${key}`}>{issue}</small>}</label>;
  }
  function intervalFields(label: string, top: string, bottom: string, interval: Interval) {
    const expected = hasBounds(interval) || !!(current(top, interval.top).trim() || current(bottom, interval.bottom).trim());
    return <>{field(`${label} · верх`, top, interval.top, { expected })}{field(`${label} · низ`, bottom, interval.bottom, { expected })}</>;
  }
  function changeLayerCount(next: number) {
    setFieldErrors({});
    const added = Array.from({ length: Math.max(0, next - count) }, () => nextLayerId.current++);
    setLayerIds([...layerIds.slice(0, next), ...added]);
  }
  return <form className="well-editor" ref={form} aria-labelledby="editor-title" onSubmit={submit} noValidate>
    <div className="panel-head"><h2 id="editor-title">{isNew ? 'Добавить скважину' : `Редактировать скважину № ${well.number}`}</h2><button type="button" aria-label="Закрыть редактор" title="Закрыть редактор" disabled={busy} onClick={close}><Icon name="close" /></button></div>
    {position && <div className="anchor-links editor-anchors" aria-label="Показать на чертеже">
      <button type="button" className="layer-link" onClick={() => onLocate({ point: position.mouth, bottom: position.bottom })}>Скважина</button>
      {([['Устье', position.mouth], [position.bottom_depth_m == null ? 'Забой' : `Забой: ${meters(position.bottom_depth_m)} м от устья`, position.bottom], ['Вода по листу', position.water],
        ['Вода по сохранённой отметке', position.water_table_point]] as const).map(([label, point]) => point &&
        <button key={label} type="button" className="layer-link" onClick={() => onLocate({ point })}>{label}</button>)}
    </div>}
    <div className="form-body" ref={body}><div className="form-grid">{field('Номер скважины', 'number', well.number, { text: true, required: true })}{field('Устье, м', 'mouth', well.mouth_elevation, { required: true })}{field('Вода, м', 'water', well.water_elevation)}</div>
      <p className="editor-hint">Номер и отметка устья обязательны. Отметку воды можно оставить пустой, если её нет на листе.</p>
      <h3>Литология</h3>
      <div className="table-tools layer-count-tools">
        <label>Количество слоёв <select name="layerCount" value={count} disabled={busy} onChange={event => changeLayerCount(Number(event.target.value))}>
          {Array.from({ length: 19 }, (_, i) => <option key={i} value={i}>{i}</option>)}
        </select></label>
        <button type="button" disabled={count >= 18 || busy} onClick={() => changeLayerCount(count + 1)}>Добавить слой</button>
      </div>
      <datalist id="lithologies">{lithologies.map(rock => <option key={rock} value={rock} />)}</datalist>
      {!count && <p className="missing-text">Добавьте слой и заполните оба поля.</p>}
      {layerIds.map((id, i) => {
        const point = manualLayers?.find(item => item.index === id) ?? position?.layers.find(item => item.index === id);
        return <div className="editor-layer" key={id}>
          <div className="form-grid layer-form">
            <div>{field(`Подошва слоя ${i + 1}, м`, `height${id}`, well.layers[id]?.bottom_elevation, { required: true })}
              {point && <button type="button" className="layer-link" aria-label={`Показать сохранённую подошву слоя ${i + 1}`}
                onClick={() => onLocate({ point })}>Показать точку</button>}
            </div>
            {field(`Описание слоя ${i + 1}`, `rock${id}`, well.layers[id]?.description, { text: true, required: true })}
          </div>
          <button type="button" className="remove-layer" disabled={busy} aria-label={`Удалить слой ${i + 1}`}
            onClick={() => { setFieldErrors({}); setLayerIds(layerIds.filter(layerId => layerId !== id)); }}>Удалить слой</button>
        </div>;
      })}
      <h3>Интервалы оруднения, м от устья</h3><div className="form-grid interval-form">{intervalFields('≥ 0,01%', 'top', 'bottom', well.uranium_001)}{intervalFields('< 0,01%', 'lowTop', 'lowBottom', well.uranium_below_001)}</div>
      {Object.keys(fieldErrors).length > 0 && <p className="missing-text" role="alert">Таблица не сохранена. Исправьте выделенные поля.</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {refresh && <button type="button" onClick={refresh}>Обновить таблицу</button>}</div>
    <div className="panel-foot">{!isNew && <button type="button" disabled={busy} onClick={() => { if (window.confirm('Удалить эту скважину из таблицы?')) remove(); }}>Удалить скважину</button>}<button className="primary" disabled={busy}><Icon name="check" />Сохранить</button></div>
  </form>;
}

createRoot(document.getElementById('root')!).render(<App />);
