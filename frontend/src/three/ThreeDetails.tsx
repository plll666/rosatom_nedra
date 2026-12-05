import { layerRef, linkKey, type LayerCorrelation, type LayerRef, type SceneGroup, type SceneLayer, type SceneWell } from './sceneData';

const groups = [
  { id: 'layers', label: 'Слои', color: '#b8a585' },
  { id: 'correlations', label: 'Связи слоёв', color: '#3e6971' },
  { id: 'traces', label: 'Контуры с листа', color: '#bf852c' },
  { id: 'water', label: 'Вода', color: '#3581ae' },
  { id: 'ore', label: 'Оруденение', color: '#b84840' },
  { id: 'lowOre', label: 'Оруденение', color: '#597a59' },
] as const satisfies readonly { id: SceneGroup; label: string; color: string }[];

type FiltersProps = {
  wells: readonly SceneWell[];
  visibleWellNumbers: ReadonlySet<string>;
  visibleGroups: ReadonlySet<SceneGroup>;
  oreThresholds: readonly [string, string];
  onWellChange: (number: string, visible: boolean) => void;
  onGroupChange: (group: SceneGroup, visible: boolean) => void;
};

export function ThreeFilters({ wells, visibleWellNumbers, visibleGroups, oreThresholds, onWellChange, onGroupChange }: FiltersProps) {
  if (!wells.length) return null;
  return <section className="three-filters" aria-label="Фильтры 3D-разреза">
    <h3>Фильтры</h3>
    <fieldset>
      <legend>Скважины</legend>
      <div className="three-well-filters">
        {wells.map(well => <label className="three-check" key={well.number}>
          <input type="checkbox" checked={visibleWellNumbers.has(well.number)}
            onChange={event => onWellChange(well.number, event.currentTarget.checked)} />
          {well.number}
        </label>)}
      </div>
    </fieldset>
    <fieldset className="three-data-filters">
      <legend>Слои и отметки</legend>
      {groups.map(group => <label className="three-check" key={group.id}>
        <input type="checkbox" checked={visibleGroups.has(group.id)}
          onChange={event => onGroupChange(group.id, event.currentTarget.checked)} />
        <i style={{ backgroundColor: group.color }} aria-hidden="true" />
        <span>{group.label}{group.id === 'ore' && ` ${oreThresholds[0]}`}{group.id === 'lowOre' && ` ${oreThresholds[1]}`}</span>
      </label>)}
    </fieldset>
  </section>;
}

type LithologyLegendProps = {
  wells: readonly SceneWell[];
  visibleWellNumbers: ReadonlySet<string>;
  showLayers: boolean;
  selectedLayer?: SceneLayer;
  onOpenSymbols: () => void;
};

export function ThreeLithologyLegend({ wells, visibleWellNumbers, showLayers, selectedLayer, onOpenSymbols }: LithologyLegendProps) {
  const entries = new Map<string, { layer: SceneLayer; count: number }>();
  if (showLayers) {
    for (const well of wells) {
      if (!visibleWellNumbers.has(well.number)) continue;
      for (const layer of well.layers) {
        const entry = entries.get(layer.lithology);
        if (entry) entry.count++;
        else entries.set(layer.lithology, { layer, count: 1 });
      }
    }
  }
  const rows = [...entries.values()].sort((a, b) => a.layer.description.localeCompare(b.layer.description, 'ru'));

  return <details className="three-lithology-legend">
    <summary>Легенда литологий</summary>
    <p>Палитра 3D-модели. Штриховки исходного разреза смотрите в справочнике.</p>
    {rows.length ? <table>
      <thead><tr><th scope="col">Порода</th><th scope="col">Интервалы</th></tr></thead>
      <tbody>{rows.map(({ layer, count }) => {
        const selected = layer.lithology === selectedLayer?.lithology;
        return <tr className={selected ? 'lithology-selected' : undefined} key={layer.lithology}>
          <th scope="row"><span className="three-rock">
            <i style={{ backgroundColor: layer.color }} aria-hidden="true" />
            <span>{layer.description}{selected && <small>Выбранный слой</small>}</span>
          </span></th>
          <td>{count}</td>
        </tr>;
      })}</tbody>
    </table> : <p>{showLayers ? 'Нет видимых интервалов.' : 'Слои скрыты фильтром.'}</p>}
    <button className="quiet" type="button" onClick={onOpenSymbols}>Условные обозначения</button>
  </details>;
}

type LinkPanelProps = {
  links: LayerCorrelation[]; linking: boolean; first?: LayerRef; message: string; selected?: string;
  start: (first?: LayerRef, replace?: LayerCorrelation) => void; cancel: () => void;
  decide: (link: LayerCorrelation, status: 'confirmed' | 'rejected' | 'reset') => void;
  focus: (link: LayerCorrelation) => void;
};

export function LinkPanel({ links, linking, first, message, selected, start, cancel, decide, focus }: LinkPanelProps) {
  return <section className="three-selection link-panel" aria-label="Корреляция слоёв">
    <h3>Корреляция слоёв</h3>
    {linking ? <>
      <p role="status">{first ? `Выбрано: № ${first.number}, слой ${first.index + 1}. Выберите слой другой скважины.` :
        'Выберите первый слой на модели или в таблице.'}</p>
      <button type="button" onClick={cancel}>Отменить выбор</button>
    </> : <button type="button" onClick={() => start()}>Связать слои</button>}
    {message && <p role="status">{message}</p>}
    <details>
      <summary>Предложения и решения ({links.length})</summary>
      {links.map(link => {
        const { left, leftWell, right, rightWell, status } = link;
        const a = layerRef(leftWell, left), b = layerRef(rightWell, right);
        const id = linkKey(a, b);
        return <div className={selected === id ? 'link-row selected' : 'link-row'} key={id}>
          <button type="button" className="layer-link" onClick={() => focus(link)}>
            {leftWell.number} · {left.index + 1} ↔ {rightWell.number} · {right.index + 1}
          </button>
          <span>{status === 'confirmed' ? 'Подтверждена' : status === 'rejected' ? 'Отклонена' : 'Предложение'}</span>
          <div className="link-actions">
            {status !== 'confirmed' && <button type="button" onClick={() => decide(link, 'confirmed')}>Принять</button>}
            {status !== 'rejected' && <button type="button" onClick={() => decide(link, 'rejected')}>Отклонить</button>}
            <button type="button" onClick={() => start(a, link)}>Перепривязать</button>
            {status && <button type="button" onClick={() => decide(link, 'reset')}>Сбросить</button>}
          </div>
        </div>;
      })}
    </details>
  </section>;
}

type SelectionProps = {
  well: SceneWell;
  layer: SceneLayer | undefined;
  formatMeters: (value: number | null) => string;
  canLocate: boolean;
  onLocate: () => void;
};

export function ThreeSelection({ well, layer, formatMeters, canLocate, onLocate }: SelectionProps) {
  const rows: readonly [name: string, value: number | null][] = layer ? [
    ['Отметка кровли', layer.topElevation],
    ['Отметка подошвы', layer.bottomElevation],
    ['Глубина верха от устья', layer.topDepth],
    ['Глубина низа от устья', layer.bottomDepth],
    ['Мощность', layer.thickness],
  ] : [
    ['Отметка устья', well.mouthElevation],
    ['Отметка забоя', well.bottomElevation],
    ['Отметка воды', well.waterElevation],
  ];

  return <section className="three-selection" aria-label="Выбранный объект" aria-live="polite">
    <h3>Скважина {well.number}{layer ? ` · слой ${layer.index + 1}` : ''}</h3>
    {layer && <div className="three-rock">
      <i style={{ backgroundColor: layer.color }} aria-hidden="true" />
      {layer.description}
    </div>}
    <dl>{rows.map(([name, value]) => <div key={name}>
      <dt>{name}</dt><dd>{value === null ? '—' : `${formatMeters(value)} м`}</dd>
    </div>)}</dl>
    {layer && <>
      <button type="button" className="three-locate" disabled={!canLocate}
        aria-describedby={!canLocate ? 'three-no-position' : undefined} onClick={onLocate}>Показать на разрезе</button>
      {!canLocate && <p id="three-no-position">Нет доступной привязки этого слоя к исходнику.</p>}
    </>}
  </section>;
}
