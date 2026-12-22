// The first slow cycle starts during contact in the archived box push.
export const firstPushStep = 7;
export const openingStep = (t) => 4 + 34 * Math.max(0, Math.min(1, t / 10));

export function cycle(k) {
  return (
    [7, 2.5, 1.5, 1, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4][k] ?? 0.4
  );
}

// Relative opacity of the three future control steps in the full pushes.
export const previewOpacity = [0.9, 0.54, 0.26];

// Fade in the object outline as it separates by half to two screen pixels.
// Yaw contributes only for the square footprint, which repeats every quarter turn.
export function objectVisibility(shape, [x, y, yaw], [px, py, angle], pixelSize) {
  const translation = Math.hypot(px - x, py - y);
  const turn = angle - yaw;
  const rotation = turn - Math.round(turn / (Math.PI / 2)) * (Math.PI / 2);
  const cornerShift = shape === 'box' ? 0.05 * Math.SQRT2 * Math.abs(Math.sin(rotation / 2)) : 0;
  const pixels = (translation + cornerShift) / pixelSize;
  const t = Math.max(0, Math.min(1, (pixels - 0.5) / 1.5));
  return t * t * (3 - 2 * t);
}
