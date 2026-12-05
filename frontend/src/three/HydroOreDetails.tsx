import type { FocusTarget, Geometry } from '../GeometryOverlay';
import './hydroOreDetails.css';

const oreFields = ['uranium_001', 'uranium_below_001'] as const;
const legends = {
  'annex-10': { title: 'Приложение 10', labels: ['≥ 0,01%', '< 0,01%'] },
  'annex-66': { title: 'Приложение 66', labels: ['метропроцент ≥ 0,075', 'метропроцент < 0,075'] },
} as const;
const unknownLabels = ['Первая категория таблицы', 'Вторая категория таблицы'] as const;
const waterFormat = new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const oreFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 5 });

type Interval = { top: number | null; bottom: number | null };
type ReviewIssue = { field: string; message: string };

export function isHydroOreReview(issue: Pick<ReviewIssue, 'field'>): boolean {
  return issue.field === 'water' || issue.field === 'ore_proposal' || oreFields.some(field => field === issue.field);
}

export type HydroOreDetailsProps = {
  well: { mouth_elevation: number | null; water_elevation: number | null } & Record<typeof oreFields[number], Interval>;
  geometry?: Geometry['wells'][number] | null;
  geometrySource?: Geometry['source'];
  oreLegend: string | null;
  /** Замечания /review уже отфильтрованы по индексу выбранной строки таблицы. */
  review?: readonly ReviewIssue[];
  canLocate: boolean;
  onLocate: (target: FocusTarget) => void;
};

function observedWaterDepth(geometry: HydroOreDetailsProps['geometry']): number | null {
  if (!geometry?.water) return null;
  const { water, mouth, bottom, m_per_px: scale } = geometry;
  if (!Number.isFinite(scale) || scale <= 0 || !Number.isFinite(water.y) ||
      !Number.isFinite(mouth.y) || !Number.isFinite(bottom.y) || bottom.y <= mouth.y ||
      water.y < mouth.y || water.y > bottom.y) return null;
  return (water.y - mouth.y) * scale;
}

function intervalText({ top, bottom }: Interval, formatValue: (value: number) => string): string {
  if (top === null && bottom === null) return 'Нет данных об интервале';
  return `Верх ${top === null ? 'не указан' : formatValue(top)}, низ ${bottom === null ? 'не указан' : formatValue(bottom)}`;
}

export function HydroOreDetails({
  well, geometry, geometrySource, oreLegend, review = [], canLocate, onLocate,
}: HydroOreDetailsProps) {
  const mouth = well.mouth_elevation;
  const water = well.water_elevation;
  const tableDepth = mouth === null || water === null ? null : mouth - water;
  const observedDepth = observedWaterDepth(geometry);
  const observedElevation = mouth === null || observedDepth === null ? null : mouth - observedDepth;
  const residual = geometry?.rms_m;
  const observedPoint = geometry?.water;
  const tablePoint = geometry?.water_table_point;
  const legend = oreLegend === 'annex-10' || oreLegend === 'annex-66' ? legends[oreLegend] : null;
  const labels = legend?.labels ?? unknownLabels;
  const hasOreBounds = oreFields.some(field => well[field].top !== null || well[field].bottom !== null);
  const issues = new Set(review.filter(isHydroOreReview).map(issue => {
    // Без выбранной легенды /review использует подписи Приложения 10 по умолчанию.
    if (legend) return issue.message;
    const index = oreFields.findIndex(field => field === issue.field);
    if (index < 0) return issue.message;
    const fallback = `Интервал ${legends['annex-10'].labels[index]}:`;
    return issue.message.startsWith(fallback)
      ? `${unknownLabels[index]}: ${issue.message.slice(fallback.length).trimStart()}`
      : issue.message;
  }));

  return <section className="hydro-ore" aria-label="Гидрогеология и оруденение">
    <h4>Вода</h4>
    <dl>
      <div><dt>Абсолютная отметка по таблице</dt>
        <dd>{water === null ? 'Нет данных' : `${waterFormat.format(water)} м`}</dd></div>
      {tableDepth !== null && <div><dt>Глубина от устья по таблице</dt>
        <dd>{waterFormat.format(tableDepth)} м</dd></div>}
      <div><dt>Наблюдение по листу{observedPoint && geometrySource === 'ocr' ? ' (точка OCR)' : ''}</dt>
        <dd>{observedDepth === null ? (observedPoint ? 'Глубина по точке недоступна' : 'Нет точки наблюдения') :
          <>{waterFormat.format(observedDepth)} м от устья{observedElevation !== null &&
            <><br />абс. отметка {waterFormat.format(observedElevation)} м</>}</>}</dd></div>
      {residual != null && <div className={residual > .5 ? 'hydro-ore__warning' : undefined}>
        <dt>Расхождение по воде</dt>
        <dd>{waterFormat.format(residual)} м{residual > .5 && ' · допуск 0,5 м превышен'}</dd>
      </div>}
    </dl>
    {(observedPoint || tablePoint) && <div className="hydro-ore__links" role="group" aria-label="Показать воду на исходнике">
      {observedPoint && <button type="button" className="layer-link" disabled={!canLocate}
        onClick={() => onLocate({ point: observedPoint })}>Точка наблюдения на листе</button>}
      {tablePoint && <button type="button" className="layer-link" disabled={!canLocate}
        onClick={() => onLocate({ point: tablePoint })}>Расчётная точка по таблице</button>}
    </div>}

    <h4>Оруденение</h4>
    <p>{legend?.title ?? 'Легенда не определена. Пороги категорий не подписаны.'}</p>
    <table aria-label="Интервалы оруденения из таблицы">
      <thead><tr>
        <th scope="col">Категория</th><th scope="col">Глубина от устья, м</th>
        {mouth !== null && <th scope="col">Абс. отметка, м</th>}
      </tr></thead>
      <tbody>{oreFields.map((field, index) => {
        const interval = well[field];
        return <tr key={field}>
          <th scope="row">{labels[index]}</th>
          <td>{intervalText(interval, depth => oreFormat.format(depth))}</td>
          {mouth !== null && <td>{interval.top === null && interval.bottom === null ? '—' :
            intervalText(interval, depth => oreFormat.format(mouth - depth))}</td>}
        </tr>;
      })}</tbody>
    </table>
    {hasOreBounds && mouth === null && <p>Для расчёта абсолютных отметок нужна отметка устья.</p>}
    {issues.size > 0 && <ul className="hydro-ore__review" aria-label="Геологическая проверка воды и оруденения">
      {[...issues].map(message => <li key={message}>{message}</li>)}
    </ul>}
  </section>;
}
