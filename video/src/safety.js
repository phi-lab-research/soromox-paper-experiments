import { blue, gray, green, ink, line, orange, paper, purple, sat } from './drawing.js';

// Schematic two-dimensional slice of tendon input space. Each displacement
// is perpendicular to the boundary of its own halfspace.
export function project(v, n, b) {
  const along = Math.max(0, (v[0] * n[0] + v[1] * n[1] - b) / (n[0] ** 2 + n[1] ** 2));
  return v.map((x, i) => x - along * n[i]);
}
const zero = [1175, 690];
const nominal = project(zero, [-1, 0], -1600);
const safe = project(nominal, [1, 1], 2050);

// The blue tip closes the gap to the target. The orange arm stops at
// the obstacle while the reaction force builds along the contact normal.
function taskIcon(g, x, y, t, contact) {
  const { ellipse, rect, path, layer } = g;
  const u = sat(t / 1.75);
  const progress = u * u * (3 - 2 * u);
  const color = contact ? orange : blue;
  const endX = -32 + (contact ? 55 : 78) * progress;
  const endY = 53 - 17 * progress;
  const spine = Array.from({ length: 33 }, (_, i) => {
    const s = i / 32;
    return [-32 + (endX + 32) * s * s, -51 + (endY + 51) * s];
  });
  layer(1, x, y, () => {
    if (contact) ellipse(60, 36, 24, 24, purple);
    path(spine, color, 26);
    ellipse(endX, endY, 13, 13, color);
    rect(-59, -67, 54, 16, ink, 4);
    rect(-53, -52, 42, 6, gray, 2);
    if (!contact) {
      path(
        [
          [endX, endY],
          [46, 36],
        ],
        gray,
        3,
        [6, 5],
      );
      ellipse(endX, endY, 4, 4, paper);
      path(
        Array.from({ length: 49 }, (_, k) => [
          46 + 19 * Math.cos((k * Math.PI) / 24),
          36 + 19 * Math.sin((k * Math.PI) / 24),
        ]),
        green,
        5,
      );
    } else {
      const load = sat((t - 1.75) / 0.7);
      if (load > 0) {
        const left = 36 - 62 * load;
        path(
          [
            [36, 10],
            [36, 56],
          ],
          ink,
          2,
          [4, 4],
        );
        path(
          [
            [36, 36],
            [left, 36],
          ],
          ink,
          5,
        );
        if (load > 0.24)
          path(
            [
              [left + 12, 25],
              [left, 36],
              [left + 12, 47],
            ],
            ink,
            5,
          );
      }
    }
  });
}

export function safety(g, t) {
  const { text, roman, rect, path, arrow, layer, ellipse, math, note } = g;
  const enter = (start, fn) => layer(sat((t - start) / 0.42), 0, 0, fn);
  const coral = '#be3914';
  enter(0, () => {
    rect(80, 198, 888, 148, ink, 5);
    rect(82, 200, 884, 144, paper, 4);
    text('Soft robot dynamics', 524, 236, 34, ink, '600');
    math('affine', 524, 300, 45);
  });
  enter(0.35, () => {
    arrow(
      [
        [112, 346],
        [112, 541],
        [177, 541],
      ],
      (t - 0.35) / 0.85,
    );
    arrow(
      [
        [112, 541],
        [112, 805],
        [177, 805],
      ],
      (t - 1.2) / 1.15,
      orange,
    );
    text('Automatic differentiation', 576, 390, 32, gray);
  });
  function condition(start, y, contact) {
    const color = contact ? coral : blue;
    enter(start, () => {
      rect(180, y - 107, 792, 214, color, 5);
      rect(182, y - 105, 788, 210, paper, 4);
      taskIcon(g, 270, y, t - start, contact);
      text(contact ? 'HOCBF' : 'HOCLF', 366, y - 60, 37, color, '600', 'left');
      text(
        contact ? 'High-Order Control Barrier Function' : 'High-Order Control Lyapunov Function',
        366,
        y - 3,
        31,
        ink,
        '500',
        'left',
      );
      text(
        contact ? 'Limit the contact force to 5 N' : 'Reduce the tip position error',
        366,
        y + 56,
        30,
        gray,
        '500',
        'left',
      );
    });
  }
  condition(0.95, 541, false);
  condition(2.05, 805, true);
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
    math('nominalInput', 1122, 878, 42);
    text('Nominal input', 1161, 879, 33, blue, '500', 'left');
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
      '#0ead6920',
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
    math('safeInput', 1533, 878, 42);
    text('Safe input', 1580, 879, 33, coral, '500', 'left');
    step(nominal, safe, 6.35, orange);
    ellipse(...nominal, 10, 10, blue);
  });
  enter(7.55, () => math('safeInput', 1420, 536, 43));
  note(
    t < 3.35
      ? 'SoRoMoX differentiates the tracking and force constraints along the robot dynamics.'
      : t < 5.7
        ? 'The HOCLF projection gives the minimum-norm input for tip tracking.'
        : t < 7.8
          ? 'The HOCBF projects the nominal input onto the set of safe inputs.'
          : 'Both projections have closed-form solutions. The force limit takes priority over tracking.',
  );
}
