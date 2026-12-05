import { measureLens } from './lensMeasurements';
import type { projectTrace } from './sectionTraces';

type LensSelectionProps = {
  name: string;
  projection: NonNullable<ReturnType<typeof projectTrace>> | undefined;
  geometryPending: boolean;
  formatMeters: (value: number) => string;
};

export function LensSelection({ name, projection, geometryPending, formatMeters }: LensSelectionProps) {
  const measurements = projection && measureLens(projection);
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
  </section>;
}
