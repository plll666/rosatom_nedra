import type { SceneGroup, SceneLayer, SceneWell } from './sceneData';

const groups = [
  { id: 'layers', label: 'Слои', color: '#b8a585' },
  { id: 'water', label: 'Вода', color: '#3581ae' },
  { id: 'ore', label: 'Оруденение ≥ 0,01%', color: '#b84840' },
  { id: 'lowOre', label: 'Оруденение < 0,01%', color: '#597a59' },
] as const satisfies readonly { id: SceneGroup; label: string; color: string }[];

type FiltersProps = {
  wells: readonly SceneWell[];
  visibleWellNumbers: ReadonlySet<string>;
  visibleGroups: ReadonlySet<SceneGroup>;
  onWellChange: (number: string, visible: boolean) => void;
  onGroupChange: (group: SceneGroup, visible: boolean) => void;
};

export function ThreeFilters({ wells, visibleWellNumbers, visibleGroups, onWellChange, onGroupChange }: FiltersProps) {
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
        {group.label}
      </label>)}
    </fieldset>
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
