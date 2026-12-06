import { useEffect, useMemo, useRef, useState } from 'react';
import { createBoreholeRenderer, interpretationColors } from './sceneRenderer';
import type { CameraView, SceneHover } from './sceneRenderer';
import { metricProfileLayout } from './profileLayout';
import type { ProfileReferenceData } from './ProfileReference';
import type { LayerCorrelation, SceneGroup, SceneModel, SceneSelection } from './sceneData';
import type { projectTrace, SectionTrace } from './sectionTraces';
import './scene.css';

type Props = {
  model: SceneModel;
  profileReference?: ProfileReferenceData | null;
  visibleWellNumbers: ReadonlySet<string>;
  visibleGroups: ReadonlySet<SceneGroup>;
  selection: SceneSelection | null;
  onSelect: (selection: SceneSelection | null) => void;
  traces: readonly NonNullable<ReturnType<typeof projectTrace>>[];
  onTraceSelect: (trace: SectionTrace) => void;
  onLinkSelect: (link: LayerCorrelation) => void;
  activeTrace?: string;
  activeLink?: string;
};

const cameraViews: ReadonlyArray<[CameraView, string]> = [
  ['fit', 'Вписать'], ['front', 'Вид спереди'], ['isometric', 'Изометрия'],
];

export default function BoreholeScene({ model, profileReference, visibleWellNumbers, visibleGroups, selection, onSelect, traces,
  onTraceSelect, onLinkSelect, activeTrace, activeLink }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const tooltip = useRef<HTMLDivElement>(null);
  const dispatch = useRef(onSelect);
  const dispatchTrace = useRef(onTraceSelect);
  const dispatchLink = useRef(onLinkSelect);
  const renderer = useRef<ReturnType<typeof createBoreholeRenderer> | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);
  const [reduceMotion, setReduceMotion] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const metricLayout = useMemo(() => metricProfileLayout(model.wells, profileReference), [model.wells, profileReference]);
  const hasWells = model.wells.length > 0;
  const hasVisibleWells = model.wells.some(well => visibleWellNumbers.has(well.number));
  const showCorrelations = visibleGroups.has('correlations');
  const visibleCorrelations = showCorrelations ? model.correlations.filter(({ leftWell, rightWell, status }) =>
    status !== 'rejected' && visibleWellNumbers.has(leftWell.number) && visibleWellNumbers.has(rightWell.number)) : [];
  const manualTraces = visibleGroups.has('traces') && traces.some(item => !item.trace.imageProposal);
  const imageProposals = visibleGroups.has('traces') && traces.some(item => item.trace.imageProposal);
  const hasOre = model.wells.some(well => visibleWellNumbers.has(well.number) &&
    ((visibleGroups.has('ore') && well.ore) || (visibleGroups.has('lowOre') && well.lowOre)));

  useEffect(() => { dispatch.current = onSelect; }, [onSelect]);
  useEffect(() => { dispatchTrace.current = onTraceSelect; }, [onTraceSelect]);
  useEffect(() => { dispatchLink.current = onLinkSelect; }, [onLinkSelect]);

  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => setReduceMotion(query.matches);
    query.addEventListener('change', update);
    return () => query.removeEventListener('change', update);
  }, []);

  useEffect(() => {
    if (!hasWells || unavailable || !host.current || !labels.current) return;
    const viewport = host.current;
    const updateHover = (hover: SceneHover) => {
      const element = tooltip.current;
      if (!element) return;
      if (!hover) {
        element.hidden = true;
        return;
      }
      element.textContent = hover.text;
      element.hidden = false;
      const x = Math.max(4, Math.min(hover.x + 14, viewport.clientWidth - element.offsetWidth - 8));
      const y = Math.max(4, Math.min(hover.y + 14, viewport.clientHeight - element.offsetHeight - 8));
      element.style.transform = 'translate(' + x + 'px, ' + y + 'px)';
    };
    let current: ReturnType<typeof createBoreholeRenderer>;
    try {
      current = createBoreholeRenderer(viewport, labels.current, value => dispatch.current(value), trace => dispatchTrace.current(trace),
        link => dispatchLink.current(link),
        updateHover, () => setUnavailable(true));
    } catch {
      setUnavailable(true);
      return;
    }
    renderer.current = current;
    return () => {
      current.dispose();
      renderer.current = null;
    };
  }, [hasWells, unavailable]);

  useEffect(() => {
    renderer.current?.setVisibility(visibleWellNumbers, visibleGroups);
  }, [visibleWellNumbers, visibleGroups, hasWells, unavailable]);

  useEffect(() => {
    renderer.current?.setModel(model, traces, metricLayout);
  }, [model, traces, metricLayout, hasWells, unavailable]);

  useEffect(() => {
    renderer.current?.setSelection(selection);
  }, [selection, hasWells, unavailable]);

  useEffect(() => {
    renderer.current?.setInterpretationSelection(activeTrace, activeLink);
  }, [activeTrace, activeLink, hasWells, unavailable]);

  useEffect(() => {
    renderer.current?.setAutoRotate(autoRotate && !reduceMotion && hasVisibleWells);
  }, [autoRotate, reduceMotion, hasVisibleWells, hasWells, unavailable]);

  return <section className="borehole-scene" aria-label="Трёхмерный геологический разрез">
    {hasWells && !unavailable && <>
      <div className="borehole-scene__viewport" ref={host}>
        <div className="borehole-scene__labels" ref={labels} />
        <div className="borehole-scene__tooltip" ref={tooltip} hidden aria-hidden="true" />
      </div>
      <div className="borehole-scene__camera" aria-label="Управление камерой">
        {cameraViews.map(([view, label]) =>
          <button type="button" key={view} disabled={!hasVisibleWells}
            onClick={() => renderer.current?.moveCamera(view)}>{label}</button>)}
        {!reduceMotion && <button type="button" disabled={!hasVisibleWells} aria-pressed={autoRotate}
          onClick={() => setAutoRotate(active => !active)}>Автовращение</button>}
      </div>
      <div className="borehole-scene__key" aria-label="Обозначения 3D-разреза">
        {(visibleCorrelations.length > 0 || manualTraces || imageProposals || hasOre) && <ul>
          {visibleCorrelations.some(link => !link.status) && <li>
            <i className="stratum proposed" style={{ color: interpretationColors.proposed }} aria-hidden="true" />Предполагаемый пласт
          </li>}
          {visibleCorrelations.some(link => link.status === 'confirmed') && <li>
            <i className="stratum" style={{ color: interpretationColors.confirmed }} aria-hidden="true" />Подтверждённый пласт
          </li>}
          {hasOre && <li><i className="ore-lens" aria-hidden="true" />Рудные линзы и тела · предположение</li>}
          {manualTraces && <li>
            <i className="traced" style={{ color: interpretationColors.traced }} aria-hidden="true" />Контур с листа
            {traces.some(item => item.base && !item.trace.imageProposal) && <small className="borehole-scene__trace-note">(обводка поверх скважин)</small>}
          </li>}
          {imageProposals && <li>
            <i className="proposed" style={{ color: interpretationColors.imageProposal }} aria-hidden="true" />Предложение по изображению
          </li>}
        </ul>}
        <small>{metricLayout ? 'Расстояния вдоль профиля в метрах' : 'Расстояния между скважинами условные'}</small>
        {visibleCorrelations.length > 0 && <small>Глубина пластов по Z условная · границы по данным скважин</small>}
        {hasOre && <small>Оруднение: интервалы по таблице; соединение, эллиптическое выклинивание и ширина условные</small>}
        {showCorrelations && !visibleCorrelations.length && hasVisibleWells && <small>Для видимых скважин нет подходящих связей</small>}
      </div>
      {!hasVisibleWells && <p className="borehole-scene__message" role="status">Выберите скважины в фильтре</p>}
    </>}
    {unavailable && <p className="borehole-scene__message" role="status">
      3D-просмотр недоступен. Таблица и исходный разрез доступны.
    </p>}
    {!hasWells && !unavailable && <p className="borehole-scene__message" role="status">
      {model.needsPageGeometry ? 'Нет привязки скважин к этой странице. Добавьте опорные точки на исходном разрезе.'
        : 'Нет данных для 3D. Добавьте скважины и отметки в таблицу.'}
    </p>}
  </section>;
}
