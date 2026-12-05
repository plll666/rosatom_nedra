import type { FocusTarget, Geometry } from '../GeometryOverlay';
import { findLensCrossings } from './lensCrossings';
import { measureLens } from './lensMeasurements';
import type { projectTrace, SectionTrace } from './sectionTraces';
import './lensCrossings.css';

export type LensSelectionProps = {
  name: string;
  projection: NonNullable<ReturnType<typeof projectTrace>> | undefined;
  geometryPending: boolean;
  formatMeters: (value: number) => string;
  /** Selected contour from resolveTrace, in the current source image's pixels. */
  resolvedTrace?: SectionTrace;
  geometry?: Geometry | null;
  onLocateCrossing?: (target: FocusTarget) => void;
  onLocateTrace?: () => void;
};

const contourStatus = {
  intersection: 'Пересечение по контуру',
  touch: 'Касание по контуру',
  outside: 'Нет пересечения с контуром',
  unavailable: 'Ось скважины недоступна',
} as const;

export function LensSelection({ name, projection, geometryPending, formatMeters,
  resolvedTrace, geometry, onLocateCrossing, onLocateTrace }: LensSelectionProps) {
  const measurements = projection && measureLens(projection);
  const crossings = resolvedTrace && geometry && !geometryPending
    ? findLensCrossings(resolvedTrace, geometry.wells) : null;
  const byWell = new Map(crossings?.map(crossing => [crossing.number, crossing]));
  const observations = new Map(resolvedTrace?.observations?.map(({ number, status }) => [number, status]));
  const wellNumbers = [...new Set([...byWell.keys(), ...observations.keys()])];

  return <section className="three-selection" aria-label="Выбранная линза" aria-live="polite">
    <h3 className="three-rock">{name}</h3>
    {measurements ? <>
      <dl>
        <div>
          <dt>Абсолютные отметки</dt>
          <dd>{formatMeters(measurements.minElevation)} – {formatMeters(measurements.maxElevation)} м</dd>
        </div>
        <div>
          <dt>Макс. вертикальная мощность</dt>
          <dd>{formatMeters(measurements.maxThickness)} м</dd>
        </div>
      </dl>
      <p>Расчётные величины по контуру и вертикальной привязке.</p>
    </> : <p>{geometryPending ? 'Загружаем вертикальную привязку листа…' :
      projection ? 'Для расчёта нужны непрерывные кровля и подошва с общей проекцией по X.' :
        'Для расчёта нужны опорные скважины, охватывающие контур, с отметками устьев и вертикальным масштабом листа.'}</p>}
    {resolvedTrace && <section className="lens-crossings" aria-label="Пересечения со скважинами">
      <h4>Пересечения со скважинами</h4>
      {!crossings?.some(row => row.status === 'intersection') && <p>{
        geometryPending ? 'Загружаем оси скважин…' :
          crossings?.some(row => row.status !== 'unavailable') ? 'По нанесённому контуру нет интервалов в привязанных скважинах.' :
            'Для расчёта нужны контур линзы и привязанные оси скважин.'
      }</p>}
      {wellNumbers.length > 0 && <ul>
        {wellNumbers.map(number => {
          const crossing = byWell.get(number);
          const observation = observations.get(number);
          return <li key={number}>
            <strong>№ {number}</strong>
            <span>{contourStatus[crossing?.status ?? 'unavailable']}</span>
            {crossing?.intervals.map(({ entry, exit, startsAtMouth, endsAtBottom }, index) => <div key={index}>
              {entry.depth !== null && exit.depth !== null ? <span>
                Глубины от устья · {startsAtMouth ? 'устье' : 'вход'} {formatMeters(entry.depth)} м
                {' → '}{endsAtBottom ? 'забой' : 'выход'} {formatMeters(exit.depth)} м
              </span> : <span>Глубины недоступны без вертикального масштаба.</span>}
            </div>)}
            {observation && <span className="lens-crossing-observation">Наблюдение · {
              observation === 'absent' ? 'Тело отсутствует' : 'Данных нет'
            }</span>}
            {onLocateCrossing && crossing?.intervals[0] && <button type="button" className="three-locate"
              aria-label={`Показать пересечение скважины № ${number} на исходнике`}
              onClick={() => onLocateCrossing({ point: crossing.intervals[0].entry.point })}>
              Показать на исходнике
            </button>}
          </li>;
        })}
      </ul>}
    </section>}
    {onLocateTrace && <button type="button" className="three-locate" onClick={onLocateTrace}>Показать контур на исходнике</button>}
  </section>;
}
