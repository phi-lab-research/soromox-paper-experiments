// The studio pass and the numerical overlays use the same simulation clock.
export const responseX = [260, 727, 1194, 1661];
export const revealTime = (i) => 0.6 + i * 0.92;
export function responseFrame(t, i) {
  // Advance by one 100 ms interval, then hold the sampled state.
  return 5 * Math.max(0, i - 1 + Math.min(1, Math.max(0, (t - revealTime(i)) / 0.83)));
}
