import type { Geometry } from '../GeometryOverlay';
import './reviewGaps.css';

const oreFields = ['uranium_001', 'uranium_below_001'] as const;
const oreLabels = {
  'annex-10': ['≥ 0,01%', '< 0,01%'],
  'annex-66': ['метропроцент ≥ 0,075', 'метропроцент < 0,075'],
} as const;
const oreCategories = ['категория 1', 'категория 2'] as const;

type Interval = { top: number | null; bottom: number | null };
type Row = {
  number: string;
  mouth_elevation: number | null;
  water_elevation: number | null;
  layers: readonly { bottom_elevation: number | null; description: string }[];
} & Record<typeof oreFields[number], Interval>;

type ReviewIssue = { index: number; number?: string; field: string; message: string };
type EditorField = 'number' | 'mouth' | 'water' | 'layerCount';
type Note = { message: string; field?: EditorField };

export type ReviewGapsProps = {
  /** Строки в порядке исходной таблицы, по которой получен /review. */
  rows: readonly Row[];
  geometry: Geometry | null;
  review: readonly ReviewIssue[];
  oreLegend: keyof typeof oreLabels | null;
  disabled?: boolean;
  onEdit: (index: number, field: EditorField) => void;
};

function hasBottomDepth(anchor?: Geometry['wells'][number]): boolean {
  if (!anchor) return false;
  const depth = anchor.bottom_depth_m ?? (anchor.bottom.y - anchor.mouth.y) * anchor.m_per_px;
  return Number.isFinite(depth) && depth > 0;
}

function collectGroups({ rows, geometry, review, oreLegend }: ReviewGapsProps) {
  const anchors = new Map(geometry?.wells.map(well => [well.number, well]));
  const profile = new Map(geometry?.profile_reference?.wells.map(well => [well.number, well]));
  const reviewsByIndex = new Map<number, ReviewIssue[]>();
  for (const issue of review) {
    const row = rows[issue.index];
    if (!row || (issue.number !== undefined && issue.number !== row.number)) continue;
    const issues = reviewsByIndex.get(issue.index) ?? [];
    issues.push(issue);
    reviewsByIndex.set(issue.index, issues);
  }

  return rows.flatMap((row, index) => {
    const anchor = anchors.get(row.number);
    const observation = profile.get(row.number);
    const hasBinding = anchor || observation || geometry?.manual_layers?.[row.number]?.length;
    const depth = observation?.bottom_depth_m;
    const hasProfileDepth = depth != null && Number.isFinite(depth) && depth > 0;
    const notes: Note[] = [];
    if (row.mouth_elevation === null) notes.push({ message: 'Нет отметки устья.', field: 'mouth' });
    if (row.water_elevation === null) {
      notes.push({ message: 'Отметка воды не определена. Сверьте, есть ли она на листе.', field: 'water' });
    }
    if (hasBinding && !hasProfileDepth && !hasBottomDepth(anchor)) {
      notes.push({ message: 'Глубина забоя не определена по привязке.' });
    }
    if (!row.layers.length) notes.push({ message: 'В таблице нет данных о слоях.', field: 'layerCount' });
    row.layers.forEach((layer, layerIndex) => {
      const missing = [];
      if (layer.bottom_elevation === null) missing.push('отметка подошвы');
      if (!layer.description.trim()) missing.push('литология');
      if (missing.length) {
        notes.push({ message: `Слой ${layerIndex + 1} — нет данных (${missing.join(', ')}).`, field: 'layerCount' });
      }
    });
    oreFields.forEach((field, oreIndex) => {
      const { top, bottom } = row[field];
      if ((top === null) === (bottom === null)) return;
      const label = oreLegend ? oreLabels[oreLegend][oreIndex] : oreCategories[oreIndex];
      const missing = top === null ? 'верхняя' : 'нижняя';
      notes.push({ message: `Оруденение (${label}) — не указана ${missing} граница.` });
    });

    if (anchor?.rms_m != null && Number.isFinite(anchor.rms_m) && anchor.rms_m > .5) {
      notes.push({ message: 'Отметка воды расходится с наблюдением на листе более чем на 0,5 м.', field: 'water' });
    }
    for (const issue of reviewsByIndex.get(index) ?? []) {
      let message = issue.message.trim();
      const oreIndex = oreFields.findIndex(field => field === issue.field);
      if (!oreLegend && oreIndex >= 0) {
        // Без выбранной легенды /review подставляет пороги приложения 10.
        const prefix = `Интервал ${oreLabels['annex-10'][oreIndex]}:`;
        if (message.startsWith(prefix)) {
          message = `Оруденение (${oreCategories[oreIndex]}) — ${message.slice(prefix.length).trimStart()}`;
        }
      }
      const field = issue.field === 'water' || issue.field === 'number' ? issue.field
        : issue.field.startsWith('layer-') ? 'layerCount' : undefined;
      if (message) notes.push({ message, field });
    }

    const field = notes.find(note => note.field)?.field ?? 'number';
    return notes.length ? [{
      index,
      number: row.number,
      messages: [...new Set(notes.map(note => note.message))],
      field,
    }] : [];
  });
}

export function ReviewGaps(props: ReviewGapsProps) {
  const groups = collectGroups(props);
  if (!groups.length) return null;

  return <details className="review-gaps">
    <summary>Требует сверки <span>Скважин — {groups.length}</span></summary>
    <ul className="review-gaps__wells">
      {groups.map(({ index, number, messages, field }) => <li key={index}>
        <div className="review-gaps__well">
          <strong>Скважина № {number}</strong>
          <button type="button" disabled={props.disabled}
            aria-label={`Редактировать скважину № ${number}`}
            onClick={() => props.onEdit(index, field)}>Редактировать</button>
        </div>
        <ul className="review-gaps__notes">
          {messages.map(message => <li key={message}>{message}</li>)}
        </ul>
      </li>)}
    </ul>
  </details>;
}
