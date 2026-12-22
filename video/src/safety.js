import { blue, gray, ink, line, orange, paper, sat } from './drawing.js';

// Schematic two-dimensional slice of tendon input space. Each displacement
// is perpendicular to the boundary of its own halfspace.
export function project(v, n, b) {
  const along = Math.max(0, (v[0] * n[0] + v[1] * n[1] - b) / (n[0] ** 2 + n[1] ** 2));
  return v.map((x, i) => x - along * n[i]);
}
const zero = [1175, 690];
const nominal = project(zero, [-1, 0], -1600);
const safe = project(nominal, [1, 1], 2050);

export function safety(g, t) {
  const { text, roman, rect, path, arrow, layer, ellipse, math, note } = g;
  const enter = (start, fn) => layer(sat((t - start) / 0.42), 0, 0, fn);
  const coral = '#be3914';
  const block = (x, y, w, color, label, eq, size) => {
    rect(x - w / 2, y - 80, w, 160, color, 5);
    rect(x - w / 2 + 2, y - 78, w - 4, 156, paper, 4);
    text(label, x, y - 38, 34, color, '600');
    math(eq, x, y + 28, size);
  };
  enter(0, () => block(524, 278, 888, ink, 'Soft robot dynamics', 'affine', 47));
  enter(0.55, () => {
    arrow(
      [
        [126, 358],
        [126, 579],
        [209, 579],
      ],
      (t - 0.55) / 0.95,
    );
    arrow(
      [
        [126, 579],
        [126, 818],
        [209, 818],
      ],
      (t - 1.5) / 0.95,
      orange,
    );
    text('Automatic differentiation', 590, 427, 34, gray);
  });
  enter(1.35, () => block(592, 579, 760, blue, 'HOCLF   ·   Tip tracking', 'clfSet', 39));
  enter(2.35, () =>
    block(592, 818, 760, coral, 'HOCBF   ·   Contact force limit of 5 N', 'cbfSet', 39),
  );
  path(
    [
      [1020, 201],
      [1020, 918],
    ],
    line,
    2,
  );
  enter(2.8, () => {
    roman('Quadratic program for each projection', 1465, 232, 41);
    math('projectionQP', 1465, 321, 45);
    rect(1080, 401, 770, 405, '#f6f8f9');
  });
  const step = (from, to, start, color) => {
    const u = sat((t - start) / 1.25);
    const f = u * u * (3 - 2 * u);
    const p = from.map((x, i) => x + f * (to[i] - x));
    if (f > 0.05) arrow([from, p], 1, color);
    ellipse(...p, 10, 10, color);
  };
  enter(3.35, () => {
    rect(1600, 401, 250, 405, '#dceef7');
    path(
      [
        [1600, 401],
        [1600, 806],
      ],
      blue,
      4,
    );
    text('HOCLF', 1725, 761, 33, blue, '600');
    math('inputZero', 1175, 738, 39);
    math('projectClf', 1268, 882, 46);
    step(zero, nominal, 3.9, blue);
    ellipse(...zero, 9, 9, ink);
  });
  enter(5.05, () => math('nominalInput', 1647, 692, 43));
  enter(5.7, () => {
    g.polygon(
      [
        [1080, 401],
        [1649, 401],
        [1244, 806],
        [1080, 806],
      ],
      '#f1552e26',
    );
    path(
      [
        [1244, 806],
        [1649, 401],
      ],
      orange,
      4,
    );
    text('HOCBF', 1200, 452, 33, coral, '600');
    math('projectCbf', 1668, 882, 46);
    step(nominal, safe, 6.35, orange);
    ellipse(...nominal, 10, 10, blue);
  });
  enter(7.55, () => math('safeInput', 1420, 536, 43));
  note(
    t < 3.35
      ? 'Differentiating along the soft robot dynamics gives two constraints on tendon inputs.'
      : t < 5.7
        ? 'The first projection gives the minimum-norm input for tip tracking.'
        : t < 7.8
          ? 'The second projection enforces the contact force limit.'
          : 'Both projections have closed-form solutions. The force limit takes priority over tracking.',
  );
}
