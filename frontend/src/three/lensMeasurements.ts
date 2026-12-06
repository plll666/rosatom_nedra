import type { projectTrace } from './sectionTraces';

type ProjectedTrace = NonNullable<ReturnType<typeof projectTrace>>;

export function measureLens(projection: Pick<ProjectedTrace, 'roof' | 'base'>) {
  const { roof, base } = projection;
  if (!base || roof.length < 3 || roof.length !== base.length) return null;

  let minElevation = Infinity;
  let maxElevation = -Infinity;
  let maxThickness = 0;
  // The projection samples both lines at the same X coordinates. Between
  // adjacent vertices both lines, and therefore their difference, are linear.
  for (const [index, top] of roof.entries()) {
    const bottom = base[index];
    const thickness = top.y - bottom.y;
    if (!Number.isFinite(top.x) || top.x !== bottom.x ||
        (index > 0 && top.x <= roof[index - 1].x) ||
        !Number.isFinite(thickness) || thickness < 0) return null;
    minElevation = Math.min(minElevation, bottom.y);
    maxElevation = Math.max(maxElevation, top.y);
    maxThickness = Math.max(maxThickness, thickness);
  }
  return maxThickness > 0 ? { minElevation, maxElevation, maxThickness } : null;
}
