import { lazy, Suspense, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { Brand, Footer, RosatomMenu } from './Brand';
import { Legend } from './Legend';
import { ManualHorizontalScale } from './ManualHorizontalScale';
import { SectionImage, type OverlayLink, type TraceMode } from './SectionImage';
import { demoTrace, isLens, projectTrace, resolveTrace, type SectionTrace } from './three/sectionTraces';
import type { FocusTarget, Geometry, LayerPlacement } from './GeometryOverlay';
import { buildSceneModel, interpretCorrelations, layerRef, linkKey, updateLink, type LayerCorrelation, type LayerRef,
  type LinkDecision, type SceneGroup, type SceneSelection } from './three/sceneData';
import { LensSelection } from './three/LensSelection';
import { ProfileReference } from './three/ProfileReference';
import { ReviewGaps } from './three/ReviewGaps';
import { LayerEvidence } from './three/LayerEvidence';
import { HydroOreDetails, isHydroOreReview } from './three/HydroOreDetails';
import { InterpretationTransferControls } from './three/InterpretationTransferControls';
import { mergeInterpretation, readInterpretation, writeInterpretation, type Interpretation, type TransferFile } from './three/interpretationTransfer';
import { LinkPanel, ThreeFilters, ThreeLithologyLegend, ThreeSelection } from './three/ThreeDetails';
import './style.css';

const BoreholeScene = lazy(() => import('./three/BoreholeScene'));
const defaultSceneGroups: ReadonlySet<SceneGroup> = new Set(['layers', 'correlations', 'traces', 'water', 'ore']);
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
type GeometryResult = { project: Project; page: number; revision: number; value: Geometry | null; failed: boolean };
type View = 'source' | 'three' | 'compare';
type Extraction = { id: string; page: number; state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  stage: string; started_at: string; logs: { text: string }[]; error: string | null;
  passes: { source: string; labels: number; seconds: number }[] };
type ReviewIssue = { index: number; number?: string; field: string; message: string };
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
  cube: 'm12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm0 9 8-4.5M12 12 4 7.5M12 12v9',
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
  const [geometryResult, setGeometryResult] = useState<GeometryResult>();
  const [geometryRevision, setGeometryRevision] = useState(0);
  const [hoveredWell, setHoveredWell] = useState<string>();
  const [highlighted, setHighlighted] = useState<FocusTarget & { tick: number }>();
  const focusSequence = useRef(0);
  const [selection, setSelection] = useState<number | null>(0);
  const [selectedLayerIndex, setSelectedLayerIndex] = useState<number>();
  const [view, setView] = useState<View>('source');
  const [hiddenWells, setHiddenWells] = useState<ReadonlySet<string>>(() => new Set());
  const [visibleGroups, setVisibleGroups] = useState(defaultSceneGroups);
  const [editing, setEditing] = useState<Well>();
  const [placement, setPlacement] = useState<LayerPlacement>();
  const [traceMode, setTraceMode] = useState<TraceMode>();
  const [traceEdit, setTraceEdit] = useState<SectionTrace>();
  const [activeTrace, setActiveTrace] = useState<string>();
  const [pageInterpretation, setPageInterpretation] = useState<{
    key: string; data: ReturnType<typeof readInterpretation>;
  }>();
  const [linkDraft, setLinkDraft] = useState<{ first?: LayerRef; replace?: LayerCorrelation }>();
  const [activeLink, setActiveLink] = useState<string>();
  const [linkMessage, setLinkMessage] = useState('');
  const [overlayOpacity, setOverlayOpacity] = useState(.75);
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
  const sourcePane = useRef<HTMLDivElement>(null);
  const currentGeometry = geometryResult && geometryResult.project === project &&
    geometryResult.page === page && geometryResult.revision === geometryRevision ? geometryResult : undefined;
  const geometry = currentGeometry?.value ?? null;
  const rows = project?.table.boreholes ?? [];
  const thresholds: [string, string] = project?.ore_legend === 'annex-66'
    ? ['метропроцент ≥ 0,075', 'метропроцент < 0,075']
    : project?.ore_legend === 'annex-10' ? ['≥ 0,01%', '< 0,01%'] : ['категория 1', 'категория 2'];
  const canExtract = project && !project.demo && !project.extracted_pages.includes(page);
  const hasMissing = rows.some(needsReview);
  const selectedReview = review.filter(issue => issue.index === selection);
  const generalSelectedReview = selectedReview.filter(issue => !isHydroOreReview(issue));
  const isThree = view !== 'source';
  const comparing = view === 'compare';
  const traceKey = project && `nedra:section-traces:v1:${project.demo ? 'demo' : project.id}:${page}`;
  const localInterpretation = pageInterpretation?.key === traceKey ? pageInterpretation?.data : undefined;
  const linkDecisions = localInterpretation?.links;
  const baseModel = useMemo(() => buildSceneModel(project?.table.boreholes ?? [], geometry, project?.page_count ?? 1), [project, geometry]);
  const sceneModel = useMemo(() => ({ ...baseModel, correlations: interpretCorrelations(baseModel, linkDecisions ?? []) }),
    [baseModel, linkDecisions]);
  const automaticTraces = geometry?.auto_traces;
  const traces = useMemo(() => {
    const savedTraces = localInterpretation?.traces ?? [];
    const savedIds = new Set(savedTraces.map(trace => trace.id));
    const items = project?.demo && page === 1 && !savedTraces.some(item => item.id === demoTrace.id) ?
      [demoTrace, ...savedTraces] : savedTraces;
    const proposals = (automaticTraces ?? []).filter(trace => !savedIds.has(trace.id) &&
      !localInterpretation?.hiddenProposals?.includes(trace.id));
    return [...proposals.map(trace => ({ ...trace, imageProposal: true as const })), ...items]
      .map(trace => resolveTrace(trace, geometry));
  }, [project?.demo, page, localInterpretation, automaticTraces, geometry]);
  const projectedTraces = useMemo(() => traces.flatMap(trace => {
    const projected = projectTrace(trace, geometry, sceneModel.wells);
    return projected ? [projected] : [];
  }), [traces, geometry, sceneModel]);
  const visibleWellNumbers = useMemo(() => new Set(sceneModel.wells.filter(well => !hiddenWells.has(well.number))
    .map(well => well.number)), [sceneModel, hiddenWells]);
  const selectedRow = selection === null ? undefined : rows[selection];
  const selectedRowVisible = currentGeometry && selectedRow && visibleWellNumbers.has(selectedRow.number);
  const selected = !isThree || selectedRowVisible ? selectedRow : undefined;
  const selectedGeometry = geometry?.wells.find(well => well.number === selected?.number);
  const selectedSceneWell = sceneModel.wells.find(well => well.number === selected?.number);
  const selectedSceneLayer = visibleGroups.has('layers') ?
    selectedSceneWell?.layers.find(layer => layer.index === selectedLayerIndex) : undefined;
  const imageUrl = page === 1 ? project?.image_url : `/api/projects/${project?.id}/pages/${page}`;
  const selectedTrace = traces.find(trace => trace.id === activeTrace);
  const hiddenProposals = automaticTraces?.filter(trace => localInterpretation?.hiddenProposals?.includes(trace.id) &&
    !localInterpretation.traces.some(item => item.id === trace.id));
  const lenses = traces.filter(isLens);
  const otherTraces = traces.filter(trace => !isLens(trace));
  const selectedLens = lenses.find(trace => trace.id === activeTrace);
  const sceneSelection = selected && !selectedLens
    ? { number: selected.number, layerIndex: selectedSceneLayer?.index } : null;
  const canMarkTraces = !!geometry && geometry.wells.length >= 2;
  const traceControlsDisabled = !!traceMode || !!placement || !!editing || !!busy;
  const canLocateEvidence = !imageFailed && !traceMode && !placement;

  useEffect(() => {
    setActiveTrace(undefined);
    setActiveLink(undefined);
    setLinkDraft(undefined);
    setLinkMessage('');
    function loadPageInterpretation() {
      try {
        setPageInterpretation(traceKey ? { key: traceKey, data: readInterpretation(localStorage, traceKey) } : undefined);
      } catch {
        setPageInterpretation(undefined);
      }
    }
    loadPageInterpretation();
    function sync(event: StorageEvent) {
      if (traceKey && event.storageArea === localStorage &&
          (event.key === null || [traceKey, `${traceKey}:links`, `${traceKey}:interpretation`].includes(event.key))) {
        loadPageInterpretation();
      }
    }
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, [traceKey]);

  function beginTrace(mode: TraceMode) {
    chooseView('source');
    setTraceEdit(undefined);
    setLinkDraft(undefined);
    setTraceMode(mode);
  }

  function editTrace(trace: SectionTrace) {
    locateTrace(trace, comparing ? 'compare' : 'source');
    setLinkDraft(undefined);
    setTraceEdit(trace);
    setTraceMode(isLens(trace) ? 'lens' : trace.base ? 'ribbon' : 'contact');
  }

  function saveTrace(trace: SectionTrace) {
    if (!traceKey) return;
    if (!projectTrace(trace, geometry, sceneModel.wells)) {
      throw new Error('Весь контур должен находиться между скважинами с рабочей привязкой к листу.');
    }
    try {
      const current = readInterpretation(localStorage, traceKey);
      const next = [...current.traces.filter(item => item.id !== trace.id), trace];
      storeInterpretation(traceKey, { ...current, traces: next });
    } catch { throw new Error('В этом браузере не удалось сохранить разметку.'); }
    setActiveTrace(trace.id);
    if (!comparing) chooseView('three', true);
  }

  function storeInterpretation(key: string, data: ReturnType<typeof readInterpretation>) {
    writeInterpretation(localStorage, key, data);
    setPageInterpretation({ key, data });
  }

  function setProposalHidden(ids: string[], hidden: boolean) {
    if (!traceKey) return;
    try {
      const current = readInterpretation(localStorage, traceKey);
      const next = new Set(current.hiddenProposals);
      for (const id of ids) {
        if (hidden) next.add(id); else next.delete(id);
      }
      storeInterpretation(traceKey, { ...current, hiddenProposals: [...next] });
      if (hidden && activeTrace && ids.includes(activeTrace)) {
        setActiveTrace(undefined);
        setHighlighted(undefined);
      }
    } catch { setError('Браузер не смог сохранить видимость предложения.'); }
  }

  function locateTrace(trace: SectionTrace, destination?: 'compare' | 'source') {
    if (traceControlsDisabled || imageFailed) return;
    const lens = isLens(trace);
    const nextView = destination ?? (comparing || (isThree && (lens || trace.imageProposal)) ? 'compare' : 'source');
    if ((lens || trace.imageProposal) && nextView === 'compare') {
      if (!visibleGroups.has('traces')) toggleGroup('traces', true);
      if (overlayOpacity === 0) setOverlayOpacity(.75);
    }
    setActiveTrace(trace.id);
    setActiveLink(undefined);
    if (view !== nextView) chooseView(nextView);
    locate({ point: trace.roof[0], bottom: trace.roof[trace.roof.length - 1] });
  }

  function endpoints(link: LayerCorrelation) {
    return [layerRef(link.leftWell, link.left), layerRef(link.rightWell, link.right)] as const;
  }

  function saveLinks(change: (links: LinkDecision[]) => LinkDecision[]) {
    if (!traceKey) return false;
    try {
      const current = readInterpretation(localStorage, traceKey);
      const next = change(current.links);
      storeInterpretation(traceKey, { ...current, links: next });
      return true;
    } catch { setLinkMessage('Браузер не смог сохранить решение. Повторите попытку.'); return false; }
  }

  function readTransfer(): Interpretation {
    if (!traceKey) throw new Error('Откройте лист для переноса интерпретации.');
    const { traces, links } = readInterpretation(localStorage, traceKey);
    return project?.demo && page === 1 && !traces.some(trace => trace.id === demoTrace.id)
      ? { links, traces: [demoTrace, ...traces] } : { links, traces };
  }

  function applyTransfer(file: TransferFile) {
    if (!traceKey) throw new Error('Откройте лист для переноса интерпретации.');
    const current = readInterpretation(localStorage, traceKey);
    const merged = mergeInterpretation(current, file, project?.demo && page === 1 ? demoTrace.id : undefined);
    if (merged.traces || merged.links) {
      try { storeInterpretation(traceKey, { ...current, ...merged.data }); }
      catch { throw new Error('Браузер не смог сохранить импортированную интерпретацию.'); }
    }
    return `Добавлено контуров — ${merged.traces}, решений по связям — ${merged.links}. ` +
      `Пропущено по совпадающим ID: контуров — ${merged.skippedTraces}, решений — ${merged.skippedLinks}.`;
  }

  function decideLink(link: LayerCorrelation, status: LinkDecision['status'] | 'reset') {
    const [a, b] = endpoints(link), id = linkKey(a, b);
    if (!saveLinks(links => status === 'reset' ? links.filter(item => linkKey(item.a, item.b) !== id) :
      updateLink(links, { a, b, status }))) return;
    setActiveLink(status === 'rejected' ? undefined : id);
    setLinkMessage(status === 'confirmed' ? 'Связь подтверждена.' : status === 'rejected' ? 'Связь отклонена.' : 'Решение сброшено.');
  }

  function selectLinkLayer(selection: SceneSelection) {
    if (!linkDraft || selection.layerIndex === undefined) return;
    const well = sceneModel.wells.find(well => well.number === selection.number);
    const layer = well?.layers.find(layer => layer.index === selection.layerIndex);
    if (!well || !layer) return;
    const b = layerRef(well, layer), a = linkDraft.first;
    if (!a) { setLinkDraft({ first: b }); setLinkMessage(''); return; }
    if (a.number === b.number) { setLinkMessage('Выберите слой в другой скважине.'); return; }
    const id = linkKey(a, b);
    const replaced = linkDraft.replace && endpoints(linkDraft.replace);
    if (!saveLinks(links => {
      const next = replaced && linkKey(...replaced) !== id ?
        updateLink(links, { a: replaced[0], b: replaced[1], status: 'rejected' }) : links;
      return updateLink(next, { a, b, status: 'confirmed' });
    })) return;
    setLinkDraft(undefined);
    setActiveLink(id);
    setLinkMessage('Связь подтверждена.');
  }

  function showProject(next: Project) {
    setProject(next); setPage(1); setZoom(next.demo ? 1.5 : 1); setSelection(0); setImageFailed(false); setPlacement(undefined);
    setHistoryOpen(false); setHistory([]); setHistoryError(''); setReview([]);
    setView('source'); setSelectedLayerIndex(undefined); setHiddenWells(new Set()); setVisibleGroups(defaultSceneGroups);
  }

  useEffect(() => {
    setHoveredWell(undefined); setHighlighted(undefined);
    if (!project) return;
    const controller = new AbortController();
    request<Geometry | null>(`/api/projects/${project.id}/geometry?page=${page}`, { signal: controller.signal })
      .then(value => {
        if (!controller.signal.aborted) setGeometryResult({ project, page, revision: geometryRevision, value, failed: false });
      })
      .catch(() => {
        if (!controller.signal.aborted) setGeometryResult({ project, page, revision: geometryRevision, value: null, failed: true });
      });
    return () => controller.abort();
  }, [project, page, geometryRevision]);

  useEffect(() => {
    setReview([]);
    if (!project?.table.boreholes.length) return;
    const controller = new AbortController();
    request<{ issues: ReviewIssue[] }>(`/api/projects/${project.id}/review?page=${page}`, { signal: controller.signal })
      .then(result => { if (!controller.signal.aborted) setReview(result.issues); }).catch(() => {});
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
    if (isThree && currentGeometry && selectedRow && !visibleWellNumbers.has(selectedRow.number)) {
      setSelection(null);
      setSelectedLayerIndex(undefined);
    }
  }, [isThree, currentGeometry, selectedRow, visibleWellNumbers]);

  useEffect(() => {
    if (!highlighted) return;
    const timer = window.setTimeout(() => setHighlighted(undefined), 2600);
    return () => window.clearTimeout(timer);
  }, [highlighted]);

  function locate(target: FocusTarget) {
    if (!target.bottom) setZoom(value => Math.max(value, 2.25));
    setHighlighted({ ...target, tick: ++focusSequence.current });
  }

  function chooseView(next: View, afterTrace = false) {
    if (next === 'three' && (!project || placement || (traceMode && !afterTrace))) return;
    if (next === 'compare' && (!project || placement || imageFailed)) return;
    setHoveredWell(undefined);
    if (next === 'three') setHighlighted(undefined);
    setView(next);
  }

  function locateOnSource(target: FocusTarget) {
    if (view === 'three') chooseView('source');
    locate(target);
    if (isThree) requestAnimationFrame(() => sourcePane.current?.scrollIntoView({ block: 'nearest' }));
  }

  function locateWellOnSource(index: number) {
    const position = geometry?.wells.find(well => well.number === rows[index].number);
    if (!position || imageFailed) return;
    selectWell(index);
    locateOnSource({ point: position.mouth, bottom: position.bottom });
  }

  function choosePage(next: number) {
    if (placement || traceMode) return;
    setPage(next);
    setImageFailed(false);
    setSelectedLayerIndex(undefined);
    setHiddenWells(new Set());
    if (isThree) setSelection(null);
  }

  function selectWell(index: number) {
    if (placement || traceMode) return;
    setSelection(index);
    setSelectedLayerIndex(undefined);
    if (isThree) {
      setActiveTrace(undefined);
      setActiveLink(undefined);
    }
    if (view === 'three') return;
    const position = geometry?.wells.find(well => well.number === rows[index].number);
    if (position) locate({ point: position.mouth, bottom: position.bottom });
    else setHighlighted(undefined);
  }

  function selectScene(next: SceneSelection | null) {
    if (!next) {
      setSelectedLayerIndex(undefined);
      return;
    }
    if (!visibleWellNumbers.has(next.number)) return;
    const index = rows.findIndex(well => well.number === next.number);
    if (index === -1) return;
    setSelection(index);
    setSelectedLayerIndex(next.layerIndex);
    setActiveTrace(undefined);
    setActiveLink(undefined);
    selectLinkLayer(next);
    if (comparing && next.layerIndex !== undefined) {
      const position = layerPosition(next.number, next.layerIndex);
      if (position) setHighlighted({ point: position, tick: ++focusSequence.current });
    }
  }

  function toggleWell(number: string, visible: boolean) {
    setHiddenWells(previous => {
      const next = new Set(previous);
      if (visible) next.delete(number); else next.add(number);
      return next;
    });
    if (!visible && selectedRow?.number === number) {
      setSelection(null);
      setSelectedLayerIndex(undefined);
    }
  }

  function toggleGroup(group: SceneGroup, visible: boolean) {
    setVisibleGroups(previous => {
      const next = new Set(previous);
      if (visible) next.add(group); else next.delete(group);
      return next;
    });
    if (group === 'layers' && !visible) setSelectedLayerIndex(undefined);
  }

  function layerPosition(number: string, index: number) {
    return geometry?.manual_layers?.[number]?.find(item => item.index === index)
      ?? geometry?.wells.find(well => well.number === number)?.layers.find(item => item.index === index);
  }

  function overlayLink(link: LayerCorrelation): OverlayLink | undefined {
    const midpoint = (ref: LayerRef) => {
      const top = ref.index === 0 ? geometry?.wells.find(well => well.number === ref.number)?.mouth :
        layerPosition(ref.number, ref.index - 1);
      const bottom = layerPosition(ref.number, ref.index);
      return top && bottom ? { x: (top.x + bottom.x) / 2, y: (top.y + bottom.y) / 2 } : undefined;
    };
    const [a, b] = endpoints(link);
    const start = midpoint(a), end = midpoint(b);
    return start && end ? { id: linkKey(a, b), start, end, confirmed: link.status === 'confirmed' } : undefined;
  }

  function focusLink(link: LayerCorrelation) {
    setActiveLink(linkKey(...endpoints(link)));
    setActiveTrace(undefined);
    const points = overlayLink(link);
    if (comparing && points) setHighlighted({ point: points.start, bottom: points.end, tick: ++focusSequence.current });
  }

  const overlayLinks = comparing && visibleGroups.has('correlations') ? sceneModel.correlations.flatMap(link => {
    if (link.status === 'rejected' || !visibleWellNumbers.has(link.leftWell.number) || !visibleWellNumbers.has(link.rightWell.number)) return [];
    const points = overlayLink(link);
    return points ? [points] : [];
  }) : [];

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
        setProject(await request<Project>(`/api/projects/${drawing.id}`)); setSelection(0); setSelectedLayerIndex(undefined);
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
    if (!file || busy || placement || traceMode || editing) return;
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
    if (!project || placement || traceMode) return;
    void run(recognizing, () => recognize(project, page));
  }

  function saveWell(well: Well | null, layerSources?: (number | null)[]) {
    if (!project || !editing) return;
    void run('Сохраняем таблицу…', async () => {
      const result = await request<Project>(`/api/projects/${project.id}/wells/${editIndex}`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ previous: rows[editIndex] ?? null, well, layer_sources: layerSources }),
      });
      setProject(result); setSelection(well ? editIndex : Math.max(0, editIndex - 1)); setSelectedLayerIndex(undefined);
      setEditing(undefined); setNotice('Таблица сохранена.');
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
      setSelectedLayerIndex(undefined);
      const position = imageFailed || isThree ? undefined : geometry?.wells.find(well => well.number === rows[index].number);
      const point = field === 'water' ? position?.water : field === 'mouth' ? position?.mouth : undefined;
      if (point) locate({ point });
      else if (position) locate({ point: position.mouth, bottom: position.bottom });
      else setHighlighted(undefined);
    }
    setEditing(rows[index] ?? { number: '', mouth_elevation: null, water_elevation: null, layers: [],
      uranium_001: emptyInterval(), uranium_below_001: emptyInterval() });
  }

  function editCell(index: number, field: WellField, label: string, value: ReactNode) {
    return <button type="button" className="well-cell-edit" disabled={!!busy || !!placement || !!traceMode}
      aria-label={`Изменить ${label} скважины № ${rows[index].number}`} title={`Изменить ${label}`}
      onClick={event => { event.stopPropagation(); edit(index, field); }}>{value}</button>;
  }

  function refreshEditedTable() {
    if (!project || !window.confirm('Загрузить свежую таблицу? Несохранённые правки в форме будут сброшены.')) return;
    void run('Обновляем таблицу…', async () => {
      const latest = await request<Project>(`/api/projects/${project.id}`);
      setProject(latest); setEditing(undefined);
      setSelection(Math.max(0, Math.min(editIndex, latest.table.boreholes.length - 1)));
      setSelectedLayerIndex(undefined);
      setNotice('Таблица обновлена. Откройте нужную скважину для правки.');
    });
  }

  const fileActions = <div className="file-actions">
    <div className="actions">
      <button className="primary" disabled={!!busy || !!placement || !!traceMode || !!editing} onClick={() => fileInput.current?.click()}><Icon name="upload" />Загрузить рисунок</button>
      <button className="quiet" disabled={!!busy || !!placement || !!traceMode || !!editing} onClick={openSample}>Открыть пример</button>
      {project && !isThree && <button className="create-three" disabled={!!busy || !!placement || !!traceMode || !!editing}
        title={placement ? 'Сначала сохраните или отмените положение точки' : undefined}
        onClick={() => chooseView('three')}><Icon name="cube" />Создать 3D-модель</button>}
    </div>
    <label className="auto-lithology"><input type="checkbox" checked={autoLithology} disabled={!!busy || !!editing || !!placement || !!traceMode}
      onChange={event => setAutoLithology(event.target.checked)} />Заполнять литологию по выбранной легенде</label>
    <label className="auto-lithology">Легенда пород: <select value={lithologyLegend}
      disabled={!autoLithology || !!busy || !!editing || !!placement || !!traceMode}
      onChange={event => setLithologyLegend(event.target.value as LithologyLegend | '')}>
      <option value="">Не определять породы</option><option value="appendix-10">Приложение 10</option>
      <option value="appendix-23">Приложение 23 (эталонный разрез)</option><option value="appendix-66">Приложение 66</option>
    </select></label>
    <label className="auto-lithology">Легенда оруднения: <select title="Для нового файла или первой обработки текущего файла"
      value={oreLegend} disabled={!!busy || !!editing || !!placement || !!traceMode}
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
      </section> : <div className={`workspace${editing ? ' editing-workspace' : ''}${isThree ? ' is-three' : ''}${comparing ? ' is-comparing' : ''}`}>
        <section className="panel drawing" onDragOver={event => event.preventDefault()} onDrop={dropDrawing}>
          <div className="panel-head drawing-head"><Icon name="image" /><div className="drawing-title"><h2 title={project.file_name}>{project.file_name}</h2>
            {project.demo && <span>Учебный пример</span>}</div>
            <div className="drawing-tabs" role="group" aria-label="Вид разреза">
              <button type="button" aria-pressed={view === 'source'} onClick={() => chooseView('source')}>Исходник</button>
              <button type="button" aria-pressed={view === 'three'} disabled={!!placement || !!traceMode}
                title={placement ? 'Сначала сохраните или отмените положение точки' : undefined}
                onClick={() => chooseView('three')}>3D-разрез</button>
              <button type="button" aria-pressed={comparing} disabled={!!placement || !!traceMode || imageFailed}
                onClick={() => chooseView('compare')}>Сверить с листом</button>
            </div>
            <button className="quiet legend-button" type="button" onClick={() => setShowLegend(true)}>Условные обозначения</button>
          </div>
          {!imageFailed && (canMarkTraces || isThree || traces.length > 0 || !!hiddenProposals?.length) && <div className="drawing-tools trace-tools">
            {canMarkTraces && <div role="group" aria-label="Разметка геологических границ">
              <button type="button" disabled={traceControlsDisabled} onClick={() => beginTrace('lens')}>Разметить линзу</button>
              <button type="button" disabled={traceControlsDisabled} onClick={() => beginTrace('ribbon')}>Разметить пласт</button>
              <button type="button" disabled={traceControlsDisabled} onClick={() => beginTrace('contact')}>Разметить границу</button>
            </div>}
            {lenses.length > 0 ? <div className="lens-controls" role="group" aria-label="Линзы на листе">
              <label>Линзы ({lenses.length}) <select aria-label="Выбрать линзу" value={selectedLens?.id ?? ''}
                disabled={traceControlsDisabled} onChange={event => {
                  const trace = lenses.find(item => item.id === event.currentTarget.value);
                  if (trace) locateTrace(trace);
                }}>
                <option value="" disabled>Выбрать линзу</option>
                {lenses.map(trace => <option value={trace.id} key={trace.id}>{trace.name}{trace.imageProposal ? ' · предложение по изображению' : ''}</option>)}
              </select></label>
            </div> : isThree && <span className="trace-empty">На этом листе нет размеченных линз.</span>}
            {!!otherTraces.length && <select aria-label="Показать другой контур на исходнике" value={selectedLens ? '' : activeTrace ?? ''}
              disabled={traceControlsDisabled} onChange={event => {
                const trace = otherTraces.find(item => item.id === event.currentTarget.value);
                if (trace) locateTrace(trace);
              }}>
              <option value="" disabled>Другие контуры</option>
              {otherTraces.map(trace => <option value={trace.id} key={trace.id}>{trace.name}{trace.imageProposal ? ' · предложение по изображению' : ''}</option>)}
            </select>}
            {canMarkTraces && selectedTrace && <button type="button" disabled={traceControlsDisabled}
              onClick={() => editTrace(selectedTrace)}>{selectedTrace.imageProposal ? 'Уточнить контур' :
                isLens(selectedTrace) ? 'Редактировать линзу' : 'Редактировать контур'}</button>}
            {selectedTrace?.imageProposal && <button type="button" disabled={traceControlsDisabled}
              onClick={() => setProposalHidden([selectedTrace.id], true)}>Скрыть предложение</button>}
            {!!hiddenProposals?.length && <button type="button" disabled={traceControlsDisabled}
              onClick={() => setProposalHidden(hiddenProposals.map(trace => trace.id), false)}>
              Показать скрытые предложения ({hiddenProposals.length})
            </button>}
            {traces.some(trace => trace.imageProposal) && <span className="image-proposal-key"
              title="Экспериментальный поиск замкнутых контуров">
              Пунктир — предложение по изображению
            </span>}
          </div>}
          <div className={comparing ? 'section-panes side-by-side' : 'section-panes'}>
          {isThree && <div className="three-main">
            {!currentGeometry ? <div className="empty three-empty" role="status"><strong>Загружаем данные разреза…</strong></div> :
              !sceneModel.wells.length ? <div className="empty three-empty">
                <Icon name="cube" />
                <strong>{sceneModel.needsPageGeometry ? 'Нет привязки для этой страницы' : 'Нет данных для 3D-разреза'}</strong>
                <p>{currentGeometry.failed ? 'Не удалось прочитать геометрию разреза. Вернитесь к исходнику или откройте лист повторно.' :
                  sceneModel.needsPageGeometry ? 'Проверьте, определены ли скважины на этой странице.' : 'Заполните отметки устьев и слоёв в таблице.'}</p>
                <button type="button" onClick={() => chooseView('source')}>К исходнику</button>
              </div> : <Suspense fallback={<div className="empty three-empty" role="status"><strong>Открываем 3D-разрез…</strong></div>}>
                <BoreholeScene key={`${project.id}:${page}`} model={sceneModel} profileReference={geometry?.profile_reference}
                  visibleWellNumbers={visibleWellNumbers}
                  visibleGroups={visibleGroups} selection={sceneSelection} onSelect={selectScene}
                  traces={projectedTraces} onTraceSelect={locateTrace} activeTrace={activeTrace}
                  activeLink={activeLink} onLinkSelect={focusLink} />
              </Suspense>}
          </div>}
          {(comparing || !isThree) && <div className="source-pane" ref={sourcePane}>{imageUrl && !imageFailed ? <>
            {!project.demo && <ManualHorizontalScale key={`${project.id}:${page}`} projectId={project.id} page={page}
              disabled={!!busy || !!placement || !!traceMode} onChange={() => setGeometryRevision(value => value + 1)} />}
            <SectionImage key={`${project.id}:${page}:${traceEdit?.id ?? ''}`} src={imageUrl} page={page} projectId={project.id}
            showCoordinates={!project.demo}
            zoom={zoom} failed={() => { setImageFailed(true); setPlacement(undefined); }}
            onSaved={() => setGeometryRevision(value => value + 1)} geometry={geometry}
            selected={hoveredWell ?? (isThree ? sceneSelection?.number : selected?.number)}
            placement={placement} stopPlacement={() => setPlacement(undefined)}
            traces={comparing && !visibleGroups.has('traces') ? [] : traces} activeTrace={activeTrace}
            traceMode={traceMode} traceEdit={traceEdit} stopTrace={() => { setTraceMode(undefined); setTraceEdit(undefined); }} onTraceSave={saveTrace}
            overlayLinks={overlayLinks} overlayOpacity={comparing ? overlayOpacity : 1} activeLink={activeLink}
            onLayerSelect={comparing ? (number, layerIndex) => selectScene({ number, layerIndex }) : undefined}
            onTraceSelect={locateTrace} onLinkSelect={id => {
              const link = sceneModel.correlations.find(link => linkKey(...endpoints(link)) === id);
              if (link) focusLink(link);
            }}
            onHover={setHoveredWell} highlighted={highlighted} scaleControls={<div className="zoom" role="group" aria-label="Масштаб чертежа">
              <button title="Уменьшить" aria-label="Уменьшить" disabled={zoom <= 1} onClick={() => setZoom(Math.max(1, zoom / 1.5))}><Icon name="minus" /></button>
              <button title="По ширине панели" aria-label="По ширине панели" onClick={() => setZoom(1)}><Icon name="fit" /><span>{zoom === 1 ? 'По ширине' : `${Math.round(zoom * 100)}%`}</span></button>
              <button title="Увеличить" aria-label="Увеличить" disabled={zoom >= 6} onClick={() => setZoom(Math.min(6, zoom * 1.5))}><Icon name="plus" /></button>
              {comparing && <label className="overlay-slider">Прозрачность наложения <input type="range" min="0" max="1" step=".05"
                value={overlayOpacity} onChange={event => setOverlayOpacity(Number(event.currentTarget.value))} /></label>}
            </div>} />
          </> :
             <div className="viewer"><div className="empty"><Icon name="image" /><strong>Не удалось открыть страницу</strong><p>Попробуйте выбрать другую страницу или загрузить файл заново.</p></div></div>}</div>}
          </div>
          {(!isThree || project.page_count > 1) && <div className="panel-foot"><span>{isThree ? '' : 'Исходный лист'}</span>{project.page_count > 1 && <div className="pager">
            <button disabled={page === 1 || !!busy || !!placement || !!traceMode} onClick={() => choosePage(page - 1)} aria-label="Предыдущая страница">‹</button>
            <span>Страница {page} из {project.page_count}</span>
            <button disabled={page === project.page_count || !!busy || !!placement || !!traceMode} onClick={() => choosePage(page + 1)} aria-label="Следующая страница">›</button>
          </div>}</div>}
        </section>
        <section className="panel data-panel">
           {editing ? <Editor well={editing} thresholds={thresholds} initialField={editField} isNew={editIndex === rows.length}
            otherNumbers={rows.filter((_, i) => i !== editIndex).map(row => row.number)}
            geometry={imageFailed ? null : geometry} onLocate={locateOnSource}
            busy={!!busy} error={error} refresh={conflict ? refreshEditedTable : undefined}
            close={() => { setEditing(undefined); setError(''); }} save={saveWell} remove={() => saveWell(null)} /> : <>
          <div className="panel-head"><h2>{isThree ? 'Данные 3D-разреза' : 'Скважины'} <small className="well-count">{isThree ? currentGeometry && visibleWellNumbers.size : rows.length}</small></h2>
            <button className="quiet" aria-label="Добавить скважину" title="Добавить скважину" onClick={() => edit(rows.length)} disabled={!!busy || !!placement || !!traceMode}><Icon name="plus" />Добавить</button>
          </div>
          <div className={isThree ? 'three-sidebar' : 'data-contents'}>
          <ReviewGaps key={traceKey} rows={rows} geometry={geometry} review={review} oreLegend={project.ore_legend}
            disabled={traceControlsDisabled} onEdit={(index, field) => {
              if (!imageFailed && view === 'three') chooseView('source');
              edit(index, field);
            }} />
          {isThree && currentGeometry && <>
            <ThreeFilters wells={sceneModel.wells} visibleWellNumbers={visibleWellNumbers}
              visibleGroups={visibleGroups} oreThresholds={thresholds} onWellChange={toggleWell} onGroupChange={toggleGroup} />
            {!!sceneModel.wells.length && <ThreeLithologyLegend key={`${project.id}:${page}`} wells={sceneModel.wells}
              visibleWellNumbers={visibleWellNumbers} showLayers={visibleGroups.has('layers')} selectedLayer={selectedSceneLayer}
              onOpenSymbols={() => setShowLegend(true)} />}
            {sceneModel.wells.length >= 2 && <LinkPanel links={sceneModel.correlations} linking={!!linkDraft} first={linkDraft?.first}
              selected={activeLink} message={linkMessage} start={(first, replace) => {
                if (traceMode) return;
                setVisibleGroups(previous => new Set([...previous, 'layers', 'correlations']));
                setLinkMessage(''); setLinkDraft({ first, replace });
              }} cancel={() => { setLinkDraft(undefined); setLinkMessage(''); }} decide={decideLink} focus={focusLink} />}
          </>}
          {isThree && (selectedLens ? <LensSelection name={selectedLens.imageProposal ? `${selectedLens.name} · предложение по изображению` : selectedLens.name}
            projection={projectedTraces.find(item => item.trace.id === selectedLens.id)}
            geometryPending={!currentGeometry} formatMeters={meters} resolvedTrace={selectedLens} geometry={geometry}
            onLocateCrossing={canLocateEvidence ? locateOnSource : undefined}
            onLocateTrace={traceControlsDisabled || imageFailed ? undefined : () => {
              locateTrace(selectedLens);
              if (comparing) sourcePane.current?.scrollIntoView({ block: 'nearest' });
            }} /> : selected && selectedSceneWell && selection !== null ?
            <ThreeSelection well={selectedSceneWell} layer={selectedSceneLayer} formatMeters={meters}>
              {selectedSceneLayer ? <LayerEvidence geometry={geometry} wellNumber={selected.number}
                layerIndex={selectedSceneLayer.index} description={selected.layers[selectedSceneLayer.index].description}
                drawingUnavailable={!canLocateEvidence} onLocate={locateOnSource} onOpenSymbols={() => setShowLegend(true)} />
                : <>
                  <p>Отметка устья из таблицы.{geometry?.source === 'ocr' && ' Якоря на листе предложены OCR.'}</p>
                  <ProfileReference reference={geometry?.profile_reference} selectedWellNumber={selected.number}
                    fallbackBottom={selectedGeometry && { depth: selectedGeometry.bottom_depth_m ?? null,
                      elevation: selectedSceneWell.bottomElevation }} />
                  <HydroOreDetails well={selected} geometry={selectedGeometry} geometrySource={geometry?.source}
                    oreLegend={project.ore_legend} review={selectedReview} canLocate={canLocateEvidence} onLocate={locateOnSource} />
                  {selectedGeometry ? <div className="three-source-actions" aria-label="Скважина на исходнике">
                    <button type="button" className="three-locate" disabled={!canLocateEvidence}
                      onClick={() => locateOnSource({ point: selectedGeometry.mouth })}>Показать устье</button>
                    <button type="button" className="three-locate" disabled={!canLocateEvidence}
                      onClick={() => locateOnSource({ point: selectedGeometry.bottom })}>Показать забой</button>
                  </div> : <p>Положение устья и забоя на чертеже недоступно.</p>}
                </>}
              <button type="button" className="quiet three-locate" disabled={!!busy || !!placement || !!traceMode}
                onClick={() => edit(selection)}>Редактировать скважину</button>
            </ThreeSelection>
            : currentGeometry && <ProfileReference reference={geometry?.profile_reference} />)}
          {rows.length ? <>
            {!isThree && hasMissing && <p className="table-warning">Сверьте с чертежом поля «Уточнить».</p>}
            {(!isThree || (currentGeometry && visibleWellNumbers.size > 0)) &&
              <div className="table-scroll"><table><thead><tr><th>Скважина</th><th>Устье, м</th><th>Вода, м</th><th>Слоёв</th></tr></thead><tbody>
              {rows.map((well, index) => (!isThree || visibleWellNumbers.has(well.number)) &&
                <tr key={index} className={hoveredWell === well.number ? 'hovered-well' : selection === index ? 'selected' : ''} onClick={() => selectWell(index)}>
                <th scope="row"><div className="well-cell-actions">
                  {isThree ? <button type="button" aria-pressed={selection === index}>{well.number}</button> :
                    editCell(index, 'number', 'номер', well.number)}
                  {(needsReview(well) || review.some(issue => issue.index === index)) &&
                    <span className="review-mark" aria-label="Есть замечания" title="Есть замечания">!</span>}
                  <button type="button" className="show-well"
                    disabled={!!placement || !!traceMode || (isThree && (imageFailed || !geometry?.wells.some(item => item.number === well.number)))}
                    aria-label={`Показать скважину № ${well.number} на чертеже`} title="Показать на чертеже"
                    onClick={isThree ? event => { event.stopPropagation(); locateWellOnSource(index); } : undefined}>
                    <Icon name="fit" />
                  </button>
                </div>
                </th>
                <td>{isThree ? meters(well.mouth_elevation) : editCell(index, 'mouth', 'отметку устья', well.mouth_elevation === null ? <Missing field="отметка устья" /> : meters(well.mouth_elevation))}</td>
                <td>{isThree ? meters(well.water_elevation) : editCell(index, 'water', 'отметку воды', meters(well.water_elevation))}</td>
                <td>{isThree ? well.layers.length : editCell(index, 'layerCount', 'количество слоёв', well.layers.length || <Missing field="данные о слоях" />)}</td>
              </tr>)}
            </tbody></table></div>}
            {selected && selection !== null && (!isThree || !selectedLens) && <section className="layers" aria-label={isThree ? 'Список слоёв' : `Скважина № ${selected.number}`}>
              <div className="selected-head">
                <h3>{isThree ? 'Слои скважины' : `Скважина № ${selected.number}`}</h3>
                {!isThree && <button className="quiet" disabled={!!busy || !!placement || !!traceMode} onClick={() => edit(selection)}>Редактировать скважину</button>}
              </div>
              <div className="layers-body">
                {generalSelectedReview.length > 0 && <ul className="geology-review" aria-label="Геологическая проверка скважины">
                  {generalSelectedReview.map(issue => <li key={`${issue.field}:${issue.message}`}>{issue.message}</li>)}
                </ul>}
                {!isThree && (selectedGeometry ? <>
                  <div className="anchor-links" aria-label="Показать якорь на чертеже">
                    <button type="button" className="layer-link" disabled={!!placement || imageFailed} onClick={() => locateOnSource({ point: selectedGeometry.mouth })}>Устье</button>
                    <button type="button" className="layer-link" disabled={!!placement || imageFailed} onClick={() => locateOnSource({ point: selectedGeometry.bottom })}>
                      {selectedGeometry.bottom_depth_m == null ? 'Забой' : `Забой: ${meters(selectedGeometry.bottom_depth_m)} м от устья`}
                    </button>
                  </div>
                  {geometry?.source === 'ocr' && <p>Якоря на листе предложены OCR.</p>}
                </> : <p>Положение устья и забоя на чертеже недоступно.</p>)}
                {selected.layers.length ? <table><thead><tr><th>№</th><th>Подошва, м</th><th>Литология</th></tr></thead><tbody>{selected.layers.map((layer, index) => {
                  const position = layerPosition(selected.number, index);
                  const elevation = layer.bottom_elevation;
                  const value = meters(elevation);
                  const automatic = geometry?.lithology_suggestions?.[selected.number]?.some(item => item.index === index && item.automatically_filled);
                  const inScene = visibleGroups.has('layers') && selectedSceneWell?.layers.some(item => item.index === index);
                  const layerSelected = isThree && selectedSceneLayer?.index === index;
                  return <tr key={index} className={layerSelected ? 'selected' : undefined}><td>{index + 1}</td><td>{elevation === null ? <Missing field={`подошва слоя ${index + 1}`} /> : <>
                    {isThree ? (inScene ? <button className="layer-link" aria-pressed={layerSelected} onClick={() => selectScene({ number: selected.number, layerIndex: index })}
                      aria-label={`Выбрать слой ${index + 1}: подошва ${value} м`}>{value}</button> : value) :
                      (position && !imageFailed ? <button className="layer-link" disabled={!!placement || !!traceMode} onClick={() => {
                        setSelectedLayerIndex(index);
                        locate({ point: position });
                      }}
                      aria-label={`Показать подошву ${index + 1}: ${value} м`}>{value}</button> : value)}
                    {isThree && !inScene && position && canLocateEvidence && <button type="button" className="layer-link layer-placement-link"
                      aria-label={`Показать подошву слоя ${index + 1} на чертеже`}
                      onClick={() => locateOnSource({ point: position })}>На чертеже</button>}
                    {!isThree && !imageFailed && <button className="layer-link layer-placement-link" disabled={!!placement || !!traceMode || !!busy}
                      aria-label={`${position ? 'Уточнить' : 'Указать'} подошву слоя ${index + 1} на чертеже`}
                      onClick={() => { setHighlighted(undefined); setPlacement({ number: selected.number, index, elevation }); }}>
                      {position ? 'Уточнить точку' : 'Указать на чертеже'}
                    </button>}
                  </>}</td>
                     <td>{layer.description.trim() ? <>{layer.description}{automatic && <small className="rock-source">По штриховке</small>}</>
                       : <Missing field={`литология слоя ${index + 1}`} />}</td></tr>;
                 })}</tbody></table> : <p className="missing-text">Добавьте слой и заполните отметку подошвы и литологию.</p>}
                {!isThree && <HydroOreDetails well={selected} geometry={selectedGeometry} geometrySource={geometry?.source}
                  oreLegend={project.ore_legend} review={selectedReview} canLocate={canLocateEvidence} onLocate={locateOnSource} />}
               </div></section>}
           </> : <div className="empty table-empty"><strong>{busy || 'Таблица пока пуста'}</strong><p>{busy === recognizing
             ? 'После обработки проверьте предложенные отметки по чертежу.'
             : 'Запустите поиск скважин и слоёв на этой странице или добавьте скважину вручную.'}</p>
              {canExtract && <button className="primary" disabled={!!busy || imageFailed || !!placement || !!traceMode} onClick={process}><Icon name="scan" />Распознать разрез</button>}</div>}
          {isThree && currentGeometry && sceneModel.diagnostics.length > 0 && <details className="three-diagnostics">
            <summary>Диагностика данных ({sceneModel.diagnostics.length})</summary>
            <ul>{sceneModel.diagnostics.map((message, index) => <li key={index}>{message}</li>)}</ul>
          </details>}
          </div>
          <div className="panel-foot data-foot"><span>Отметки в метрах</span>
            {rows.length > 0 && canExtract && <button className="quiet" disabled={!!busy || imageFailed || !!placement || !!traceMode} onClick={process}>Распознать страницу</button>}
            <button className="quiet" onClick={() => download(true)} disabled={!rows.length || !!busy} aria-label="Скачать JSON для проверки">JSON</button>
            <button className="export" onClick={() => download()} disabled={!rows.length || !!busy}><Icon name="download" />Скачать XLSX</button></div>
          {traceKey && imageUrl && <InterpretationTransferControls key={`${traceKey}:${imageUrl}`}
            imageUrl={imageUrl} page={page} fileName={project.file_name}
            disabled={traceControlsDisabled || imageFailed || !!linkDraft}
            read={readTransfer} apply={applyTransfer} />}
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
