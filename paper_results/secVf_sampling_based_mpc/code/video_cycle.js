export function cycle(k) {
  return (
    [5, 2.5, 1.5, 1, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4][k] ?? 0.4
  );
}

// Relative opacity of the three future control steps in the full pushes.
export const previewOpacity = [0.9, 0.54, 0.26];
