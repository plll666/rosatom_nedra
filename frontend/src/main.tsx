import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { Brand, Footer } from './Brand';
import { SectionImage } from './SectionImage';
import type { Geometry, LayerPosition } from './GeometryOverlay';
import './style.css';

type Interval = { top: number | null; bottom: number | null };
type Layer = { bottom_elevation: number | null; description: string };
type Well = { number: string; mouth_elevation: number | null; water_elevation: number | null;
  layers: Layer[]; uranium_001: Interval; uranium_below_001: Interval };
type Table = { boreholes: Well[] };
type Project = { id: string; file_name: string; image_url: string; page_count: number; demo: boolean; table: Table };
const emptyInterval = () => ({ top: null, bottom: null });
const number = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const meters = (value: number | null) => value === null ? '—' : number.format(value);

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

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Не удалось выполнить запрос. Проверьте введённые данные.');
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
  const [highlighted, setHighlighted] = useState<(LayerPosition & { number: string; tick: number })>();
  const [selection, setSelection] = useState(0);
  const [editing, setEditing] = useState<Well>();
  const [busy, setBusy] = useState('');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const fileInput = useRef<HTMLInputElement>(null);
  const rows = project?.table.boreholes ?? [];
  const selected = rows[selection];
  const selectedGeometry = geometry?.wells.find(well => well.number === selected?.number);
  const imageUrl = page === 1 ? project?.image_url : `/api/projects/${project?.id}/pages/${page}`;

  function showProject(next: Project) {
    setProject(next); setPage(1); setZoom(next.demo ? 1.5 : 1); setSelection(0); setImageFailed(false);
    localStorage.setItem('georazrez-project', next.id);
  }

  useEffect(() => {
    const id = localStorage.getItem('georazrez-project');
    if (!id) return;
    setBusy('Открываем проект…');
    request<Project>(`/api/projects/${encodeURIComponent(id)}`).then(showProject)
      .catch(() => localStorage.removeItem('georazrez-project')).finally(() => setBusy(''));
  }, []);

  useEffect(() => {
    setGeometry(null); setHoveredWell(undefined); setHighlighted(undefined);
    if (!project) return;
    const controller = new AbortController();
    request<Geometry | null>(`/api/projects/${project.id}/geometry?page=${page}`, { signal: controller.signal })
      .then(setGeometry).catch(() => {});
    return () => controller.abort();
  }, [project, page, annotationVersion]);

  function locate(layer: LayerPosition, number: string) {
    setZoom(value => Math.max(value, 2.25));
    setHighlighted(previous => ({ ...layer, number, tick: (previous?.tick ?? 0) + 1 }));
  }

  async function run(label: string, action: () => Promise<void>) {
    setBusy(label); setError(''); setNotice('');
    try { await action(); } catch (problem) { setError(problem instanceof Error ? problem.message : 'Ошибка запроса'); }
    finally { setBusy(''); }
  }

  function upload(file?: File) {
    if (!file || busy || annotationDirty) return;
    void run('Загрузка файла…', async () => {
      const body = new FormData(); body.append('file', file);
      showProject(await request<Project>('/api/projects', { method: 'POST', body }));
      setNotice('Файл открыт. Запустите поиск скважин или заполните таблицу вручную.');
    });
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

  function saveRows(boreholes: Well[], index: number) {
    if (!project) return;
    void run('Сохраняем таблицу…', async () => {
      const result = await request<Project>(`/api/projects/${project.id}/table`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ table: { boreholes } }),
      });
      setProject(result); setSelection(index); setEditing(undefined); setNotice('Таблица сохранена.');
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
      setNotice('Таблица Excel выгружена.');
    });
  }

  const [editIndex, setEditIndex] = useState(0);
  function edit(index: number) {
    setEditIndex(index); setError('');
    setEditing(rows[index] ?? { number: '', mouth_elevation: null, water_elevation: null, layers: [],
      uranium_001: emptyInterval(), uranium_below_001: emptyInterval() });
  }

  return <>
    <header><div className="wrap header-row">
      <Brand />
    </div></header>
    <main className="wrap">
      <div className="document-bar">
        <div className="document-title"><h1>Геологические разрезы</h1></div>
        <div className="actions"><button className="quiet" disabled={!!busy || annotationDirty} onClick={openSample}>Открыть пример</button>
          <button className="primary" disabled={!!busy || annotationDirty} onClick={() => fileInput.current?.click()}><Icon name="upload" />Добавить изображение</button>
        </div>
        <input ref={fileInput} type="file" aria-label="Выбрать изображение" accept=".jpg,.jpeg,.png,.tif,.tiff,.bmp,.pdf" hidden onChange={event => { upload(event.target.files?.[0]); event.target.value = ''; }} />
      </div>
      <div className="workspace">
        <section className="panel drawing" onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); upload(event.dataTransfer.files[0]); }}>
          <div className="panel-head drawing-head"><Icon name="image" /><div className="drawing-title"><h2 title={project?.file_name}>{project?.file_name ?? 'Исходный разрез'}</h2>
            {project?.demo && <span>Учебный пример</span>}</div></div>
          {project && imageUrl && !imageFailed ? <SectionImage key={`${project.id}:${page}`} src={imageUrl} page={page} projectId={project.id}
            zoom={zoom} reference={project.table} wellNumbers={rows.map(well => well.number)} failed={() => setImageFailed(true)} onDirty={setAnnotationDirty}
            onSaved={() => setAnnotationVersion(value => value + 1)} geometry={geometry} selected={hoveredWell ?? selected?.number}
            onHover={setHoveredWell} highlighted={highlighted} scaleControls={<div className="zoom" role="group" aria-label="Масштаб чертежа">
              <button title="Уменьшить" aria-label="Уменьшить" disabled={zoom <= 1} onClick={() => setZoom(Math.max(1, zoom / 1.5))}><Icon name="minus" /></button>
              <button title="По ширине панели" aria-label="По ширине панели" onClick={() => setZoom(1)}><Icon name="fit" /><span>{zoom === 1 ? 'По ширине' : `${Math.round(zoom * 100)}%`}</span></button>
              <button title="Увеличить" aria-label="Увеличить" disabled={zoom >= 6} onClick={() => setZoom(Math.min(6, zoom * 1.5))}><Icon name="plus" /></button>
            </div>} /> :
            <div className="viewer"><div className="empty"><Icon name="image" /><strong>{imageFailed ? 'Не удалось открыть страницу' : 'Загрузите геологический разрез'}</strong><p>{imageFailed ? 'Попробуйте выбрать другую страницу или загрузить файл заново.' : 'Выберите файл на компьютере или перетащите его сюда.'}</p></div></div>}
          <div className="panel-foot"><span>{project ? 'Исходный лист' : 'JPG, PNG, TIFF, BMP, PDF'}</span>{project && project.page_count > 1 && <div className="pager">
            <button disabled={page === 1 || !!busy || annotationDirty} onClick={() => { setPage(page - 1); setImageFailed(false); }} aria-label="Предыдущая страница">‹</button>
            <span>Страница {page} из {project.page_count}</span>
            <button disabled={page === project.page_count || !!busy || annotationDirty} onClick={() => { setPage(page + 1); setImageFailed(false); }} aria-label="Следующая страница">›</button>
          </div>}</div>
        </section>
        <section className="panel data-panel">
          <div className="panel-head"><h2>Скважины <small className="well-count">{rows.length}</small></h2>
            {project && <button className="quiet" aria-label="Добавить скважину" title="Добавить скважину" onClick={() => edit(rows.length)} disabled={!!busy}><Icon name="plus" />Добавить</button>}
          </div>
          {rows.length ? <>
            <div className="table-scroll"><table><thead><tr><th>Скважина</th><th>Устье, м</th><th>Вода, м</th><th>Слоёв</th></tr></thead><tbody>
              {rows.map((well, index) => <tr key={index} className={hoveredWell === well.number ? 'hovered-well' : selection === index ? 'selected' : ''} onClick={() => setSelection(index)}><th scope="row"><button aria-pressed={selection === index} onClick={() => setSelection(index)}>{well.number}</button></th><td>{meters(well.mouth_elevation)}</td><td>{meters(well.water_elevation)}</td><td>{well.layers.length}</td></tr>)}
            </tbody></table></div>
            {selected && <section className="layers" aria-label={`Скважина № ${selected.number}`}><div className="selected-head"><h3>Скважина № {selected.number}</h3><button className="quiet" disabled={!!busy} onClick={() => edit(selection)}>Редактировать</button></div>
              <div className="layers-body">{selectedGeometry && <p className={selectedGeometry.rms_m != null && selectedGeometry.rms_m > .5 ? 'geometry-warning' : undefined}>
                {geometry?.source === 'ocr' ? 'Якоря предложены OCR. ' : ''}
                {selectedGeometry.rms_m == null ? 'Масштаб не проверен по воде.' : `Расхождение по воде: ${meters(selectedGeometry.rms_m)} м.${selectedGeometry.rms_m > .5 ? ' Допуск 0,5 м превышен.' : ''}`}
              </p>}
                {selected.layers.length ? <table><thead><tr><th>№</th><th>Подошва, м</th><th>Литология</th></tr></thead><tbody>{selected.layers.map((layer, index) => {
                  const position = selectedGeometry?.layers.find(item => item.index === index);
                  const value = meters(layer.bottom_elevation);
                  return <tr key={index}><td>{index + 1}</td><td>{position ? <button className="layer-link" onClick={() => locate(position, selected.number)} aria-label={`Показать подошву ${index + 1}: ${value} м`}>{value}</button> : value}</td><td>{layer.description || '—'}</td></tr>;
                })}</tbody></table> : <p>Слои пока не указаны.</p>}
                <div className="intervals">{([['≥ 0,01%', selected.uranium_001], ['< 0,01%', selected.uranium_below_001]] as const).map(([label, interval]) => <span key={label}>Оруднение {label}: <b>{interval.top === null && interval.bottom === null ? '—' : `${meters(interval.top)}–${meters(interval.bottom)} м от устья`}</b></span>)}</div>
               </div></section>}
          </> : <div className="empty table-empty"><strong>Таблица пока пуста</strong><p>{project ? 'Можно найти подписи на листе или добавить скважину вручную.' : 'Данные скважин появятся здесь после открытия разреза.'}</p>
            {project && !project.demo && <button className="primary" disabled={!!busy || imageFailed} onClick={process}><Icon name="scan" />Найти скважины</button>}</div>}
          <div className="panel-foot data-foot"><span>Отметки в метрах</span><button className="export" onClick={download} disabled={!rows.length || !!busy}><Icon name="download" />Скачать XLSX</button></div>
        </section>
      </div>
      <div className={error && !editing ? 'status error' : 'status'} role="status">{busy || (!editing && error) || notice}</div>
    </main>
    <Footer />
    {editing && <Editor well={editing} isNew={editIndex === rows.length} busy={!!busy} error={error} close={() => { setEditing(undefined); setError(''); }} save={well => {
      const next = [...rows]; next[editIndex] = well; saveRows(next, editIndex);
    }} remove={() => saveRows(rows.filter((_, index) => index !== editIndex), Math.max(0, editIndex - 1))} />}
  </>;
}

function Editor({ well, isNew, busy, error, close, save, remove }: { well: Well; isNew: boolean; busy: boolean;
  error: string; close: () => void; save: (well: Well) => void; remove: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [count, setCount] = useState(well.layers.length);
  const [lithologies, setLithologies] = useState<string[]>([]);
  useEffect(() => {
    dialog.current?.showModal();
    const controller = new AbortController();
    request<{ lithologies: string[] }>('/api/lithologies', { signal: controller.signal })
      .then(data => setLithologies(data.lithologies)).catch(() => {});
    return () => controller.abort();
  }, []);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const text = (key: string) => String(data.get(key) ?? '').trim();
    const numeric = (key: string) => text(key) === '' ? null : Number(text(key).replace(',', '.'));
    save({ number: text('number'), mouth_elevation: numeric('mouth'), water_elevation: numeric('water'),
      layers: Array.from({ length: count }, (_, i) => ({ bottom_elevation: numeric(`height${i}`), description: text(`rock${i}`) })),
      uranium_001: { top: numeric('top'), bottom: numeric('bottom') },
      uranium_below_001: { top: numeric('lowTop'), bottom: numeric('lowBottom') } });
  }
  function field(label: string, key: string, value?: number | null): ReactNode {
    return <label>{label}<input name={key} inputMode="decimal" pattern="-?[0-9]+([.,][0-9]+)?" defaultValue={value ?? ''} /></label>;
  }
  return <dialog ref={dialog} onCancel={event => { event.preventDefault(); if (!busy) close(); }} aria-labelledby="editor-title"><form onSubmit={submit}>
    <div className="panel-head"><h2 id="editor-title">{isNew ? 'Добавить скважину' : `Скважина № ${well.number}`}</h2><button type="button" aria-label="Закрыть" disabled={busy} onClick={close}><Icon name="close" /></button></div>
    <div className="form-body"><div className="form-grid"><label>Номер скважины<input required maxLength={64} name="number" defaultValue={well.number} pattern=".*\S.*" /></label>{field('Устье, м', 'mouth', well.mouth_elevation)}{field('Вода, м', 'water', well.water_elevation)}</div>
      <h3>Литология</h3>
      <datalist id="lithologies">{lithologies.map(rock => <option key={rock} value={rock} />)}</datalist>
      {Array.from({ length: count }, (_, i) => <div className="form-grid layer-form" key={i}>{field(`Подошва слоя ${i + 1}, м`, `height${i}`, well.layers[i]?.bottom_elevation)}<label>Описание слоя {i + 1}<input name={`rock${i}`} list="lithologies" maxLength={1000} defaultValue={well.layers[i]?.description} /></label></div>)}
      <div className="table-tools"><button type="button" disabled={count >= 18 || busy} onClick={() => setCount(count + 1)}>Добавить слой</button><button type="button" disabled={!count || busy} onClick={() => setCount(count - 1)}>Убрать последний слой</button></div>
      <h3>Интервалы оруднения, м от устья</h3><div className="form-grid interval-form">{field('≥ 0,01% · верх', 'top', well.uranium_001.top)}{field('≥ 0,01% · низ', 'bottom', well.uranium_001.bottom)}{field('< 0,01% · верх', 'lowTop', well.uranium_below_001.top)}{field('< 0,01% · низ', 'lowBottom', well.uranium_below_001.bottom)}</div>
      {error && <p className="error" role="alert">{error}</p>}</div>
    <div className="panel-foot">{!isNew && <button type="button" disabled={busy} onClick={() => { if (window.confirm('Удалить эту скважину из таблицы?')) remove(); }}>Удалить скважину</button>}<button className="primary" disabled={busy}><Icon name="check" />Сохранить</button></div>
  </form></dialog>;
}

createRoot(document.getElementById('root')!).render(<App />);
