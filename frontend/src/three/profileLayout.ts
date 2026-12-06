import type { ProfileReferenceData } from './ProfileReference';
import type { SceneWell } from './sceneData';

type Station = { x: number; distance: number };

export function metricProfileLayout(wells: readonly Pick<SceneWell, 'number' | 'x'>[],
                                    reference?: ProfileReferenceData | null) {
  const scale = reference?.horizontal_scale;
  if (!reference || !scale || !wells.length) return null;
  const { start_x_px, end_x_px, length_m, m_per_px } = scale;
  if (![start_x_px, end_x_px, length_m, m_per_px].every(Number.isFinite) ||
      start_x_px < 0 || end_x_px <= start_x_px || length_m <= 0 || m_per_px <= 0) return null;
  const expectedScale = length_m / (end_x_px - start_x_px);
  if (Math.abs(m_per_px / expectedScale - 1) > 1e-8) return null;

  const distances = new Map<string, number | null>();
  for (const { number, distance_m } of reference.wells) {
    distances.set(number, distances.has(number) ? null : distance_m);
  }
  const stations: Station[] = [];
  for (const { number, x } of wells) {
    const distance = distances.get(number);
    const previous = stations.at(-1);
    if (!Number.isFinite(x) || distance == null || !Number.isFinite(distance) ||
        (previous && (previous.x >= x || previous.distance >= distance))) return null;
    stations.push({ x, distance });
  }
  const first = stations[0];
  const last = stations[stations.length - 1];
  const span = last.distance - first.distance;
  if (!Number.isFinite(span)) return null;
  const center = first.distance + span / 2;

  return {
    span,
    renderX(x: number) {
      if (x <= first.x) return first.distance - center;
      if (x >= last.x) return last.distance - center;
      const rightIndex = stations.findIndex(station => station.x >= x);
      const left = stations[rightIndex - 1];
      const right = stations[rightIndex];
      if (x === right.x) return right.distance - center;
      const fraction = (x - left.x) / (right.x - left.x);
      return left.distance - center + fraction * (right.distance - left.distance);
    },
  };
}

export type MetricProfileLayout = NonNullable<ReturnType<typeof metricProfileLayout>>;
