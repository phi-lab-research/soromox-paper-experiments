import { blue, gray, sat } from './drawing.js';
// Headings follow the main manuscript. Keep section cards readable on a silent cut.
export const sections = {
  provides: ['II', 'What SoRoMoX Provides', 'Model families and the control interface'],
  interface: ['III', 'Getting Started and User Interface', 'A Python example'],
  performance: [
    'IV',
    'Computational Performance Evaluation',
    'Compilation, differentiation, and GPU parallelization',
  ],
  cases: ['V', 'Application Case Studies', 'Identification, control, optimization, and learning'],
};
export function dividers(g) {
  return Object.fromEntries(
    Object.entries(sections).map(([id, [number, name, detail]]) => [
      id,
      (t) => {
        g.logo('soromox', 960, 280, 330, 220);
        const a = sat((t - 0.12) / 0.68);
        g.layer(a, 0, 18 * (1 - a), () => {
          g.roman(number, 960, 481, 52, blue);
          g.roman(name, 960, 599, 83);
        });
        const half = 477 * sat((t - 0.54) / 0.75);
        g.path(
          [
            [960 - half, 691],
            [960 + half, 691],
          ],
          blue,
          3,
        );
        g.layer(sat((t - 0.95) / 0.5), 0, 0, () => g.text(detail, 960, 775, 40, gray));
      },
    ]),
  );
}
