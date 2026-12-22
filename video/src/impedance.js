import { ink, blue, gray, line, paper, sat } from './drawing.js';

export function impedance(g, t) {
  const { path, rect, text, roman, math, layer, arrow, ellipse, header, note } = g;
  header(
    'Application Case Studies     /     Model-Based Control',
    'Operational-space impedance control',
  );
  const x = 1474;
  const block = (title, eq, cy, delay, size = 38) => {
    const a = sat((t - delay) / 0.5);
    layer(a, 0, 0, () => {
      rect(x - 357, cy - 65, 714, 130, blue, 4);
      rect(x - 355, cy - 63, 710, 126, '#f3f8fb', 3);
      text(title, x, cy - 28, 29, blue, '600');
      math(eq, x, cy + 23, size);
    });
  };
  block('Tip pose and velocity from the kinematics', 'taskErrors', 255, 0);
  if (t > 0.55)
    arrow(
      [
        [x, 320],
        [x, 368],
      ],
      (t - 0.55) / 0.43,
    );
  block('Impedance feedback', 'feedback', 438, 1);
  block('Partial feedback linearization and feedforward', 'comp', 631, 2.7, 37);
  const a = sat((t - 3.3) / 0.6);
  layer(a, 0, 0, () => {
    // Independently computed wrench components meet at a summing junction.
    path(
      [
        [1117, 438],
        [1072, 438],
        [1072, 759],
      ],
      blue,
      3,
    );
    arrow(
      [
        [1072, 759],
        [x - 25, 759],
      ],
      (t - 3.3) / 1.1,
    );
    arrow(
      [
        [x, 696],
        [x, 732],
      ],
      (t - 3.3) / 0.6,
    );
    ellipse(x, 759, 24, 24, ink);
    ellipse(x, 759, 21, 21, paper);
    path(
      [
        [x - 11, 759],
        [x + 11, 759],
      ],
      ink,
      3,
    );
    path(
      [
        [x, 748],
        [x, 770],
      ],
      ink,
      3,
    );
    math('wrench', x + 80, 756, 39);
  });
  if (t > 4.3)
    arrow(
      [
        [x, 783],
        [x, 816],
      ],
      (t - 4.3) / 0.4,
    );
  block('Generalized forces with gravity cancellation', 'command', 885, 4.6, 43);
  for (const [j, [label, value]] of [
    ['Position RMSE', '2.84 mm'],
    ['Orientation RMSE', '2.29°'],
  ].entries()) {
    layer(sat((t - 5.5 - 0.4 * j) / 0.55), 0, 0, () => {
      text(label, 305 + j * 477, 808, 34, gray);
      roman(value, 305 + j * 477, 889, 63, blue);
    });
  }
  note(
    t < 2.8
      ? 'Forward kinematics and the tip Jacobian give the pose and velocity errors.'
      : t < 5.6
        ? 'The controller cancels projected elastic and damping forces and null-space coupling.'
        : 'The transposed tip Jacobian maps the desired wrench to generalized forces.',
  );
}
