import { useId } from 'react';
import './profileReference.css';

export type HorizontalScale = {
  source: 'sample_manifest' | 'manual';
  start_x_px: number;
  end_x_px: number;
  length_m: number;
  m_per_px: number;
};

export type ProfileReferenceData = {
  horizontal_scale: HorizontalScale | null;
  origin_well: string | null;
  relief_status: 'missing';
  wells: readonly {
    number: string;
    mouth_elevation_m: number;
    bottom_depth_m: number | null;
    bottom_elevation_m: number | null;
    distance_m: number | null;
  }[];
};

const numberFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });
const scaleFormat = new Intl.NumberFormat('ru-RU', { maximumSignificantDigits: 5 });

function meters(value: number | null) {
  return value == null ? '—' : `${numberFormat.format(value)} м`;
}

export function ProfileReference({ reference, selectedWellNumber, fallbackBottom }: {
  reference?: ProfileReferenceData | null;
  selectedWellNumber?: string;
  fallbackBottom?: { depth: number | null; elevation: number | null };
}) {
  const titleId = useId();
  const well = reference?.wells.find(item => item.number === selectedWellNumber);
  const scale = reference?.horizontal_scale;
  const origin = reference?.origin_well;
  const observations = reference?.wells ?? [];

  return <section className={selectedWellNumber ? 'profile-reference' : 'three-selection profile-reference'} aria-labelledby={titleId}>
    <h4 id={titleId}>Пространственная привязка</h4>
    <div>
      {selectedWellNumber ? <dl>
        <div><dt>Отметка забоя</dt><dd>{meters(well?.bottom_elevation_m ?? fallbackBottom?.elevation ?? null)}</dd></div>
        <div><dt>Глубина забоя от устья</dt><dd>{meters(well?.bottom_depth_m ?? fallbackBottom?.depth ?? null)}</dd></div>
        {scale && origin && <div>
          <dt>Вдоль профиля от № {origin}</dt><dd>{meters(well?.distance_m ?? null)}</dd>
        </div>}
      </dl> : null}
    </div>
    {selectedWellNumber && (well?.bottom_depth_m != null || fallbackBottom?.depth != null) &&
      <p>Глубина по риске забоя на листе. Абсолютная отметка рассчитана от устья из таблицы.</p>}
    {scale ? <p>{scale.source === 'manual' ? 'Горизонтальный масштаб задан вручную.' :
      'Масштаб вдоль профиля по линейке учебного листа (манифест).'}
      {' '}{numberFormat.format(scale.length_m)} м на {numberFormat.format(scale.end_x_px - scale.start_x_px)} px
      {' '}({scaleFormat.format(scale.m_per_px)} м/px).
    </p> : <p>Нет подтверждённого горизонтального масштаба.</p>}
    {scale && !origin && <p>Нет калиброванной скважины для начала отсчёта.</p>}
    {(reference?.relief_status ?? 'missing') === 'missing' && <p>Нет линии рельефа.</p>}
    {observations.length ? <details>
      <summary>Отметки устьев ({observations.length})</summary>
      <p>Точечные наблюдения из таблицы в местах, отмеченных на листе.</p>
      <dl>
        {observations.map(item => <div key={item.number}>
          <dt>Скважина № {item.number}</dt><dd>{meters(item.mouth_elevation_m)}</dd>
        </div>)}
      </dl>
    </details> : <p>Нет привязанных отметок устьев.</p>}
  </section>;
}
