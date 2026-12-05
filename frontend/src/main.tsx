import { useEffect, useRef, useState, type DragEvent, type FormEvent, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { Brand, Footer, RosatomMenu } from './Brand';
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
type LithologyLegend = 'appendix-10' | 'appendix-23' | 'appendix-66';
type OreLegend = 'annex-10' | 'annex-66';
type Project = { id: string; file_name: string; image_url: string; page_count: number; demo: boolean; table: Table;
  ore_legend: OreLegend | null; extracted_pages: number[] };
type Extraction = { id: string; page: number; state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  stage: string; started_at: string; logs: { text: string }[]; error: string | null;
  passes: { source: string; labels: number; seconds: number }[] };
type ReviewIssue = { index: number; field: string; message: string };
const extractionStages: Record<string, string> = { queued: 'Ожидаем очередь…', raster: 'Готовим страницу…',
  labels: 'Читаем номера и числовые подписи…', anchors: 'Сверяем устья, воду и забои…',
  lithology: 'Определяем породы по штриховке…',
  layers: 'Ищем границы слоёв и сопоставляем штриховку…', ore: 'Сверяем интервалы оруднения…', cancelling: 'Отменяем распознавание…' };
const extractionStates = { queued: 'В очереди', running: 'В работе', done: 'Завершено', failed: 'Прервано', cancelled: 'Отменено' };
const emptyInterval = () => ({ top: null, bottom: null });
const number = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const meters = (value: number | null) => value === null ? '—' : number.format(value);
const recognizing = 'Распознаём скважины и слои…';
const hasBounds = (interval: Interval) => interval.top !== null || interval.bottom !== null;
const needsReview = (well: Well) => well.mouth_elevation === null || !well.layers.length
  || well.layers.some(layer => layer.bottom_elevation === null || !layer.description.trim())
  || [well.uranium_001, well.uranium_below_001].some(interval => (interval.top === null) !== (interval.bottom === null));

function Missing({ field }: { field: string }) {
  return <span className="missing-value" aria-label={`Уточните: ${field}`} title={`Уточните: ${field}`}>Уточнить</span>;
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
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [layerPointVersion, setLayerPointVersion] = useState(0);
  const [hoveredWell, setHoveredWell] = useState<string>();
  const [highlighted, setHighlighted] = useState<FocusTarget & { tick: number }>();
  const focusSequence = useRef(0);
  const [selection, setSelection] = useState(0);
  const [editing, setEditing] = useState<Well>();
  const [placement, setPlacement] = useState<LayerPlacement>();
  const [showLegend, setShowLegend] = useState(false);
  const [autoLithology, setAutoLithology] = useState(true);
  const [lithologyLegend, setLithologyLegend] = useState<LithologyLegend | ''>('');
  const [oreLegend, setOreLegend] = useState<OreLegend | ''>('');
  const [busy, setBusy] = useState('');
  const [extraction, setExtraction] = useState<Extraction>();
  const [cancelPending, setCancelPending] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState<Extraction[]>([]);
  const [historyError, setHistoryError] = useState('');
  const [review, setReview] = useState<ReviewIssue[]>([]);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [conflict, setConflict] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const rows = project?.table.boreholes ?? [];
  const thresholds: [string, string] = project?.ore_legend === 'annex-66'
    ? ['метропроцент ≥ 0,075', 'метропроцент < 0,075'] : ['≥ 0,01%', '< 0,01%'];
  const canExtract = project && !project.demo && !project.extracted_pages.includes(page);
  const hasMissing = rows.some(needsReview);
  const selected = rows[selection];
  const selectedReview = review.filter(issue => issue.index === selection);
  const selectedGeometry = geometry?.wells.find(well => well.number === selected?.number);
  const waterDepth = selectedGeometry?.water && selectedGeometry.rms_m != null
    ? (selectedGeometry.water.y - selectedGeometry.mouth.y) * selectedGeometry.m_per_px : null;
  const imageUrl = page === 1 ? project?.image_url : `/api/projects/${project?.id}/pages/${page}`;

  function showProject(next: Project) {
    setProject(next); setPage(1); setZoom(next.demo ? 1.5 : 1); setSelection(0); setImageFailed(false); setPlacement(undefined);
    setHistoryOpen(false); setHistory([]); setHistoryError(''); setReview([]);
  }

  useEffect(() => {
    setGeometry(null); setHoveredWell(undefined); setHighlighted(undefined);
    if (!project) return;
    const controller = new AbortController();
    request<Geometry | null>(`/api/projects/${project.id}/geometry?page=${page}`, { signal: controller.signal })
      .then(setGeometry).catch(() => {});
    return () => controller.abort();
  }, [project, page, layerPointVersion]);

  useEffect(() => {
    setReview([]);
    if (!project?.table.boreholes.length) return;
    const controller = new AbortController();
    request<{ issues: ReviewIssue[] }>(`/api/projects/${project.id}/review?page=${page}`, { signal: controller.signal })
      .then(result => setReview(result.issues)).catch(() => {});
    return () => controller.abort();
  }, [project, page]);

  const projectId = project?.id;
  useEffect(() => {
    if (!historyOpen || !projectId || extraction) return;
    const controller = new AbortController();
    setHistoryError('');
    request<Extraction[]>(`/api/projects/${projectId}/extract`, { signal: controller.signal })
      .then(setHistory).catch(problem => { if (!controller.signal.aborted) setHistoryError(problem.message); });
    return () => controller.abort();
  }, [historyOpen, projectId, extraction]);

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

  async function recognize(drawing: Project, sheet: number) {
    const endpoint = `/api/projects/${drawing.id}/extract`;
    const params = new URLSearchParams({ page: String(sheet), auto_lithology: String(autoLithology) });
    const legend = drawing.extracted_pages.length ? drawing.ore_legend : oreLegend;
    if (legend) params.set('ore_legend', legend);
    if (autoLithology && lithologyLegend) params.set('lithology_legend', lithologyLegend);
    try {
      let job = await request<Extraction>(`${endpoint}?${params}`, { method: 'POST' });
      setExtraction(job);
      while (job.state === 'queued' || job.state === 'running') {
        await new Promise(resolve => window.setTimeout(resolve, 650));
        job = await request<Extraction>(`${endpoint}/${job.id}`);
        setExtraction(job);
      }
      if (job.state === 'failed') throw new Error(job.error || 'Обработку не удалось завершить.');
      if (job.state === 'cancelled') setNotice('Распознавание отменено. Можно ввести данные вручную или запустить заново.');
      else {
        setProject(await request<Project>(`/api/projects/${drawing.id}`)); setSelection(0);
        setNotice(job.logs.map(log => log.text).join(' '));
      }
    } finally {
      setExtraction(undefined); setCancelPending(false);
    }
  }

  async function cancelRecognition() {
    if (!project || !extraction) return;
    setCancelPending(true);
    try {
      await request<Extraction>(`/api/projects/${project.id}/extract/${extraction.id}`, { method: 'DELETE' });
    } catch (problem) {
      setCancelPending(false);
      setError(problem instanceof Error ? problem.message : 'Не удалось отменить распознавание.');
    }
  }

  function upload(file?: File) {
    if (!file || busy || placement || editing) return;
    void run('Загрузка файла…', async () => {
      const body = new FormData(); body.append('file', file);
      const drawing = await request<Project>('/api/projects', { method: 'POST', body });
      showProject(drawing);
      if (drawing.page_count === 1) {
        setBusy(recognizing);
        await recognize(drawing, 1);
      } else setNotice('Выберите страницу разреза и нажмите «Распознать разрез».');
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
    void run(recognizing, () => recognize(project, page));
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

  function download(sidecar = false) {
    if (!project) return;
    void run(sidecar ? 'Готовим JSON…' : 'Готовим Excel…', async () => {
      const endpoint = `/api/projects/${project.id}/${sidecar ? 'sidecar' : 'export'}`;
      const response = await fetch(endpoint, { method: sidecar ? 'GET' : 'POST' });
      if (!response.ok) throw new Error(sidecar ? 'Не удалось подготовить JSON.' : 'Не удалось подготовить Excel.');
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement('a'); link.href = url;
      link.download = `${project.file_name.replace(/\.[^.]+$/, '')}.${sidecar ? 'json' : 'xlsx'}`;
      document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 15000);
      setNotice(sidecar ? 'Данные для проверки выгружены в JSON.' : hasMissing
        ? 'Excel выгружен. Пропуски отмечены на листах Sheet1 и «Проверка».' : 'Таблица Excel выгружена.');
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

  const fileActions = <div className="file-actions">
    <div className="actions">
      <button className="primary" disabled={!!busy || !!placement || !!editing} onClick={() => fileInput.current?.click()}><Icon name="upload" />Загрузить рисунок</button>
      <button className="quiet" disabled={!!busy || !!placement || !!editing} onClick={openSample}>Открыть пример</button>
    </div>
    <label className="auto-lithology"><input type="checkbox" checked={autoLithology} disabled={!!busy || !!editing || !!placement}
      onChange={event => setAutoLithology(event.target.checked)} />Заполнять литологию по выбранной легенде</label>
    <label className="auto-lithology">Легенда пород: <select value={lithologyLegend}
      disabled={!autoLithology || !!busy || !!editing || !!placement}
      onChange={event => setLithologyLegend(event.target.value as LithologyLegend | '')}>
      <option value="">Не определять породы</option><option value="appendix-10">Приложение 10</option>
      <option value="appendix-23">Приложение 23 (эталонный разрез)</option><option value="appendix-66">Приложение 66</option>
    </select></label>
    <label className="auto-lithology">Легенда оруднения: <select title="Для нового файла или первой обработки текущего файла"
      value={oreLegend} disabled={!!busy || !!editing || !!placement}
      onChange={event => setOreLegend(event.target.value as OreLegend | '')}>
      <option value="">Легенда неизвестна</option><option value="annex-10">Приложение 10</option><option value="annex-66">Приложение 66</option>
    </select></label>
  </div>;

  return <>
    <header><div className="wrap header-row">
      <Brand />
      <RosatomMenu />
    </div></header>
    <main className={`wrap${project ? '' : ' start-screen'}`}>
      <div className="document-bar">
        <div className="document-title"><h1>Геологические разрезы</h1></div>
        {project && fileActions}
        <input ref={fileInput} type="file" aria-label="Выбрать изображение" accept=".jpg,.jpeg,.png,.tif,.tiff,.bmp,.pdf" hidden onChange={event => { upload(event.target.files?.[0]); event.target.value = ''; }} />
      </div>
      {!project ? <section className="open-drawing" aria-labelledby="open-drawing-title" onDragOver={event => event.preventDefault()} onDrop={dropDrawing}>
        <div className="open-drawing-icon" aria-hidden="true"><Icon name="image" /></div>
        <h2 id="open-drawing-title">Откройте геологический разрез</h2>
        <p>Выберите файл или перетащите его сюда, чтобы работать с чертежом и таблицей скважин рядом.</p>
        {fileActions}
        <small>JPG, PNG, TIFF, BMP, PDF · до 320 МиБ</small>
      </section> : <div className={`workspace${editing ? ' editing-workspace' : ''}`}>
        <section className="panel drawing" onDragOver={event => event.preventDefault()} onDrop={dropDrawing}>
          <div className="panel-head drawing-head"><Icon name="image" /><div className="drawing-title"><h2 title={project.file_name}>{project.file_name}</h2>
            {project.demo && <span>Учебный пример</span>}</div>
            <button className="quiet legend-button" type="button" onClick={() => setShowLegend(true)}>Условные обозначения</button>
          </div>
          {imageUrl && !imageFailed ? <SectionImage key={`${project.id}:${page}`} src={imageUrl} page={page} projectId={project.id}
            zoom={zoom} failed={() => { setImageFailed(true); setPlacement(undefined); }}
            onSaved={() => setLayerPointVersion(value => value + 1)} geometry={geometry} selected={hoveredWell ?? selected?.number}
            placement={placement} stopPlacement={() => setPlacement(undefined)}
            onHover={setHoveredWell} highlighted={highlighted} scaleControls={<div className="zoom" role="group" aria-label="Масштаб чертежа">
              <button title="Уменьшить" aria-label="Уменьшить" disabled={zoom <= 1} onClick={() => setZoom(Math.max(1, zoom / 1.5))}><Icon name="minus" /></button>
              <button title="По ширине панели" aria-label="По ширине панели" onClick={() => setZoom(1)}><Icon name="fit" /><span>{zoom === 1 ? 'По ширине' : `${Math.round(zoom * 100)}%`}</span></button>
              <button title="Увеличить" aria-label="Увеличить" disabled={zoom >= 6} onClick={() => setZoom(Math.min(6, zoom * 1.5))}><Icon name="plus" /></button>
            </div>} /> :
             <div className="viewer"><div className="empty"><Icon name="image" /><strong>Не удалось открыть страницу</strong><p>Попробуйте выбрать другую страницу или загрузить файл заново.</p></div></div>}
           <div className="panel-foot"><span>Исходный лист</span>{project.page_count > 1 && <div className="pager">
            <button disabled={page === 1 || !!busy || !!placement} onClick={() => { setPage(page - 1); setImageFailed(false); }} aria-label="Предыдущая страница">‹</button>
            <span>Страница {page} из {project.page_count}</span>
            <button disabled={page === project.page_count || !!busy || !!placement} onClick={() => { setPage(page + 1); setImageFailed(false); }} aria-label="Следующая страница">›</button>
          </div>}</div>
        </section>
        <section className="panel data-panel">
           {editing ? <Editor well={editing} thresholds={thresholds} initialField={editField} isNew={editIndex === rows.length}
            otherNumbers={rows.filter((_, i) => i !== editIndex).map(row => row.number)}
            geometry={imageFailed ? null : geometry} onLocate={locate}
            busy={!!busy} error={error} refresh={conflict ? refreshEditedTable : undefined}
            close={() => { setEditing(undefined); setError(''); }} save={saveWell} remove={() => saveWell(null)} /> : <>
          <div className="panel-head"><h2>Скважины <small className="well-count">{rows.length}</small></h2>
            <button className="quiet" aria-label="Добавить скважину" title="Добавить скважину" onClick={() => edit(rows.length)} disabled={!!busy || !!placement}><Icon name="plus" />Добавить</button>
          </div>
          {rows.length ? <>
            {hasMissing && <p className="table-warning">Сверьте с чертежом поля «Уточнить».</p>}
            {review.length > 0 && <p className="table-warning">Геологическая проверка: {review.length}. Выберите скважину, чтобы увидеть замечания.</p>}
            <div className="table-scroll"><table><thead><tr><th>Скважина</th><th>Устье, м</th><th>Вода, м</th><th>Слоёв</th></tr></thead><tbody>
              {rows.map((well, index) => <tr key={index} className={hoveredWell === well.number ? 'hovered-well' : selection === index ? 'selected' : ''} onClick={() => selectWell(index)}>
                <th scope="row"><div className="well-cell-actions">
                  {editCell(index, 'number', 'номер', well.number)}
                  {(needsReview(well) || review.some(issue => issue.index === index)) &&
                    <span className="review-mark" aria-label="Есть замечания" title="Есть замечания">!</span>}
                  <button type="button" className="show-well" disabled={!!placement}
                    aria-label={`Показать скважину № ${well.number} на чертеже`} title="Показать на чертеже"><Icon name="fit" /></button>
                </div>
                </th>
                <td>{editCell(index, 'mouth', 'отметку устья', well.mouth_elevation === null ? <Missing field="отметка устья" /> : meters(well.mouth_elevation))}</td>
                <td>{editCell(index, 'water', 'отметку воды', meters(well.water_elevation))}</td>
                <td>{editCell(index, 'layerCount', 'количество слоёв', well.layers.length || <Missing field="данные о слоях" />)}</td>
              </tr>)}
            </tbody></table></div>
            {selected && <section className="layers" aria-label={`Скважина № ${selected.number}`}><div className="selected-head"><h3>Скважина № {selected.number}</h3><button className="quiet" disabled={!!busy || !!placement} onClick={() => edit(selection)}>Редактировать скважину</button></div>
                <div className="layers-body">
                  {selectedReview.length > 0 && <ul className="geology-review" aria-label="Геологическая проверка скважины">
                    {selectedReview.map(issue => <li key={`${issue.field}:${issue.message}`}>{issue.message}</li>)}
                  </ul>}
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
                </> : <p>Положение устья и забоя на чертеже недоступно.</p>}
                {selected.layers.length ? <table><thead><tr><th>№</th><th>Подошва, м</th><th>Литология</th></tr></thead><tbody>{selected.layers.map((layer, index) => {
                  const position = geometry?.manual_layers?.[selected.number]?.find(item => item.index === index)
                    ?? selectedGeometry?.layers.find(item => item.index === index);
                   const elevation = layer.bottom_elevation;
                   const value = meters(elevation);
                   const automatic = geometry?.lithology_suggestions?.[selected.number]?.some(item => item.index === index && item.automatically_filled);
                  return <tr key={index}><td>{index + 1}</td><td>{elevation === null ? <Missing field={`подошва слоя ${index + 1}`} /> : <>
                    {position && !imageFailed ? <button className="layer-link" disabled={!!placement} onClick={() => locate({ point: position })}
                      aria-label={`Показать подошву ${index + 1}: ${value} м`}>{value}</button> : value}
                    {!imageFailed && <button className="layer-link layer-placement-link" disabled={!!placement || !!busy}
                      aria-label={`${position ? 'Уточнить' : 'Указать'} подошву слоя ${index + 1} на чертеже`}
                      onClick={() => { setHighlighted(undefined); setPlacement({ number: selected.number, index, elevation }); }}>
                      {position ? 'Уточнить точку' : 'Указать на чертеже'}
                    </button>}
                  </>}</td>
                     <td>{layer.description.trim() ? <>{layer.description}{automatic && <small className="rock-source">По штриховке</small>}</>
                       : <Missing field={`литология слоя ${index + 1}`} />}</td></tr>;
                 })}</tbody></table> : <p className="missing-text">Добавьте слой и заполните отметку подошвы и литологию.</p>}
                  <div className="intervals">{([[thresholds[0], selected.uranium_001], [thresholds[1], selected.uranium_below_001]] as const).map(([label, interval]) => <div key={label}>
                   Оруднение {label}: {!hasBounds(interval) ? <b>—</b> : <b>
                     {interval.top === null ? <Missing field={`верхняя граница оруднения ${label}`} /> : meters(interval.top)}
                     {' — '}{interval.bottom === null ? <Missing field={`нижняя граница оруднения ${label}`} /> : meters(interval.bottom)} м от устья
                   </b>}
                 </div>)}</div>
               </div></section>}
           </> : <div className="empty table-empty"><strong>{busy || 'Таблица пока пуста'}</strong><p>{busy === recognizing
             ? 'После обработки проверьте предложенные отметки по чертежу.'
             : 'Запустите поиск скважин и слоёв на этой странице или добавьте скважину вручную.'}</p>
              {canExtract && <button className="primary" disabled={!!busy || imageFailed} onClick={process}><Icon name="scan" />Распознать разрез</button>}</div>}
           <div className="panel-foot data-foot"><span>Отметки в метрах</span>
             {rows.length > 0 && canExtract && <button className="quiet" disabled={!!busy || imageFailed || !!placement} onClick={process}>Распознать страницу</button>}
             <button className="quiet" onClick={() => download(true)} disabled={!rows.length || !!busy} aria-label="Скачать JSON для проверки">JSON</button>
             <button className="export" onClick={() => download()} disabled={!rows.length || !!busy}><Icon name="download" />Скачать XLSX</button></div>
          </>}
        </section>
       </div>}
      <div className="status-row">
        <div className={error && !editing ? 'status error' : 'status'} role="status">
          {cancelPending ? extractionStages.cancelling : extraction ? extractionStages[extraction.stage] || busy : busy || (!editing && error) || notice}
        </div>
        {extraction && <button className="quiet" disabled={cancelPending} onClick={cancelRecognition}>Отменить</button>}
        {project && !project.demo && <button className="quiet" aria-expanded={historyOpen} onClick={() => setHistoryOpen(value => !value)}>История OCR</button>}
      </div>
      {historyOpen && <section className="extraction-history" aria-label="История распознавания">
        {historyError ? <p>{historyError}</p> : history.length === 0 ? <p>Завершённых записей пока нет.</p> : <ol>
          {history.map(item => <li key={item.id}>
            <time dateTime={item.started_at}>{new Date(item.started_at).toLocaleString('ru-RU')}</time>{' · '}
            Стр. {item.page} · {extractionStates[item.state]}
            {(item.error || item.logs.length > 0) && <small>{item.error || item.logs.map(log => log.text).join(' ')}</small>}
            {item.passes.length > 0 && <small>Проходов OCR: {item.passes.length}; {item.passes.reduce((sum, pass) => sum + pass.seconds, 0).toLocaleString('ru-RU', { maximumFractionDigits: 1 })} с.</small>}
          </li>)}
        </ol>}
      </section>}
    </main>
    <Footer />
    {showLegend && <Legend close={() => setShowLegend(false)} />}
  </>;
}

function Editor({ well, thresholds, initialField, isNew, otherNumbers, geometry, onLocate, busy, error, refresh, close, save, remove }: { well: Well; thresholds: [string, string]; initialField: WellField; isNew: boolean; otherNumbers: string[]; busy: boolean;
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
  const lithologySuggestions = geometry?.lithology_suggestions?.[well.number];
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
    const removedIntervals = (['uranium_001', 'uranium_below_001'] as const)
      .flatMap((key, i) => hasBounds(well[key]) && !hasBounds(next[key]) ? [thresholds[i]] : []);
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
    <div className="form-body" ref={body}><div className="form-grid">{field('Номер скважины', 'number', well.number, { text: true, required: true })}{field('Устье, м', 'mouth', well.mouth_elevation, { required: true })}{field('Вода, м', 'water', well.water_elevation, { expected: false })}</div>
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
        const upperId = layerIds[i - 1];
        const upperUnchanged = i === 0 ? id === 0 && current('mouth', well.mouth_elevation) === initial(well.mouth_elevation)
          : upperId === id - 1 && current(`height${upperId}`, well.layers[upperId]?.bottom_elevation) === initial(well.layers[upperId]?.bottom_elevation);
        const suggestions = upperUnchanged && current(`height${id}`, well.layers[id]?.bottom_elevation) === initial(well.layers[id]?.bottom_elevation)
          ? lithologySuggestions?.find(item => item.index === id)?.names : undefined;
        return <div className="editor-layer" key={id}>
          <div className="form-grid layer-form">
            <div>{field(`Подошва слоя ${i + 1}, м`, `height${id}`, well.layers[id]?.bottom_elevation, { required: true })}
              {point && <button type="button" className="layer-link" aria-label={`Показать сохранённую подошву слоя ${i + 1}`}
                onClick={() => onLocate({ point })}>Показать точку</button>}
            </div>
            {field(`Описание слоя ${i + 1}`, `rock${id}`, well.layers[id]?.description, { text: true, required: true })}
          </div>
          {!!suggestions?.length && <div className="layer-suggestions">
            <small>Варианты по штриховке — сверьте с разрезом</small>
            {suggestions.map(name => <button key={name} type="button" disabled={busy} onClick={() => {
              setInputs(inputs => ({ ...inputs, [`rock${id}`]: name })); setFieldErrors({});
            }}>{name}</button>)}
          </div>}
          <button type="button" className="remove-layer" disabled={busy} aria-label={`Удалить слой ${i + 1}`}
            onClick={() => { setFieldErrors({}); setLayerIds(layerIds.filter(layerId => layerId !== id)); }}>Удалить слой</button>
        </div>;
      })}
      <h3>Интервалы оруднения, м от устья</h3><div className="form-grid interval-form">{intervalFields(thresholds[0], 'top', 'bottom', well.uranium_001)}{intervalFields(thresholds[1], 'lowTop', 'lowBottom', well.uranium_below_001)}</div>
      {Object.keys(fieldErrors).length > 0 && <p className="missing-text" role="alert">Таблица не сохранена. Исправьте выделенные поля.</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {refresh && <button type="button" onClick={refresh}>Обновить таблицу</button>}</div>
    <div className="panel-foot">{!isNew && <button type="button" disabled={busy} onClick={() => { if (window.confirm('Удалить эту скважину из таблицы?')) remove(); }}>Удалить скважину</button>}<button className="primary" disabled={busy}><Icon name="check" />Сохранить</button></div>
  </form>;
}

createRoot(document.getElementById('root')!).render(<App />);
