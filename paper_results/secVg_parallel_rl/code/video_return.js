// First crossing on the same piecewise-linear mean curve that the film draws.
export const returnLevel = 60;
export function minutesToReturn(series) {
  const i = series.findIndex(([, value]) => value >= returnLevel);
  if (i < 1) throw Error('Expected a crossing of the comparison level');
  const [start, before] = series[i - 1];
  const [end, after] = series[i];
  return start + ((end - start) * (returnLevel - before)) / (after - before);
}
