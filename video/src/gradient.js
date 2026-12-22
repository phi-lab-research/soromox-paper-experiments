import { blue, ink, gray, orange, line, sat } from './drawing.js';

export function gradient(g, t) {
  const { text, roman, math, node, layer, arrow, icon, path, note } = g;
  const xs = [260, 727, 1193, 1660],
    y = 384;
  const stages = [
    ['Feedback control', 'gains', 'ctl', 'ctlAdj', 10.1],
    ['Forward dynamics', 'arm', 'dyn', 'dynAdj', 7.8],
    ['Tip kinematics', 'configuration', 'kin', 'kinAdj', 5.4],
    ['Tracking loss', 'loss', 'err', 'lossAdj', 3],
  ];
  const k = [3, 5.4, 7.8, 10.1, 12.9].filter((x) => t >= x).length;
  stages.forEach(([label, symbol, eq, adj, on], i) => {
    const x = xs[i];
    layer(sat((t - i * 0.48) / 0.4), 0, 0, () => {
      node('', x, y, 375, true, 32, blue, 202);
      if (i === 2) {
        const bend = 30 + 20 * Math.sin(2 * t);
        const backbone = Array.from({ length: 24 }, (_, j) => [
          x - 24 + bend * (j / 23) ** 2,
          y - 29 - (51 * j) / 23,
        ]);
        path(backbone, blue, 7);
        g.ellipse(...backbone.at(-1), 8, 8, orange);
        g.rect(x - 40, y - 29, 32, 5, ink);
      } else icon(symbol, x, y - 55, t, 0.68);
      text(label, x, y + 5, 34, blue, '600');
      math(eq, x, y + 60, 35);
      if (i < 3)
        arrow(
          [
            [x + 188, y],
            [xs[i + 1] - 191, y],
          ],
          (t - 0.24 - i * 0.48) / 0.42,
        );
    });
    if (t > on) {
      layer(sat((t - on) / 0.4), 0, 0, () => {
        if (k === 4 - i)
          path(
            [
              [x - 145, 504],
              [x + 145, 504],
            ],
            orange,
            5,
          );
        math(adj, x, 578, 39);
      });
      if (i > 0)
        arrow(
          [
            [x - 167, 578],
            [xs[i - 1] + 167, 578],
          ],
          (t - on) / 0.86,
          orange,
          true,
        );
    }
  });
  if (t > 1.6) {
    arrow(
      [
        [727, 282],
        [727, 226],
        [260, 226],
        [260, 280],
      ],
      (t - 1.6) / 1.1,
    );
    layer(sat((t - 1.6) / 0.6), 0, 0, () => text('State feedback', 494, 197, 28, gray));
  }
  const [start, title, eq, caption] = [
    [
      0,
      'Mean weighted squared tracking error',
      'cost',
      'The controller regulates the tip position of a tendon-driven arm.',
    ],
    [
      3,
      'Loss gradient at each sampled tip position',
      'dCost',
      'Each sample contributes in proportion to its integration weight and position error.',
    ],
    [
      5.4,
      'From tip position to configuration',
      'dKin',
      'The transposed tip Jacobian maps the loss gradient to configuration space.',
    ],
    [
      7.8,
      'From acceleration to tendon forces',
      'dDyn',
      'The reverse pass through the integrator accounts for how tendon forces affect later states.',
    ],
    [
      10.1,
      'Contributions to the gain gradient',
      'dCtl',
      'Sum the contributions of the feedback gains over all controller evaluations.',
    ],
    [
      12.9,
      'Update of the PID gains',
      'gains',
      'Gradient descent updates the diagonal entries of the three gain matrices.',
    ],
  ][k];
  path(
    [
      [75, 661],
      [1845, 661],
    ],
    line,
    2,
  );
  layer(sat((t - start) / 0.34), 0, 0, () => {
    roman(title, 960, 721, 43, ink);
    math(eq, 960, 829, k === 4 ? 46 : 53);
    if (k === 0) math('phi', 260, 576, 38);
    if (k === 3 || k === 4)
      text(
        'An overbar denotes the loss gradient with respect to that variable.',
        960,
        931,
        29,
        gray,
      );
  });
  note(caption);
}
