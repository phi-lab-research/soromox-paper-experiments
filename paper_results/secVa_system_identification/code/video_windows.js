// Index zero is the initial estimate. Keep the backbone and chart clocks identical.
export const parameterEnd = 70;
export const residualEnd = 100;
const clamp = (x) => Math.max(0, Math.min(1, x));
export function iteration(k, t) {
  if (k === 0) return parameterEnd * clamp((t - 1) / 7.2);
  // The running best first improves at iteration 43. Spend most of the
  // animation on the subsequent changes.
  return 43 * clamp((t - 1) / 1.7) + (residualEnd - 43) * clamp((t - 2.7) / 6.3);
}
