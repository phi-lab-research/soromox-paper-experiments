import { blue, ink, gray, orange, line, sat } from './drawing.js';

// F_k integrates the closed loop over one interval, including the PID
// integrator. Its Jacobians include all intermediate controller evaluations.
export function gradient(g, t) {
  const { text, roman, math, node, layer, arrow, icon, path, note } = g;
  const reveal = (start, draw) => layer(sat((t - start) / 0.36), 0, 0, draw);
  const blocks = [
    ['Feedback control', 'gains', 'ctl'],
    ['Soft robot dynamics', 'arm', 'dyn'],
    ['Tip kinematics', 'tip', 'kin'],
    ['Tracking loss', 'loss', 'err'],
  ];
  blocks.forEach(([label, symbol, eq], i) => {
    const x = 260 + i * 467;
    reveal(0.34 * i, () => {
      node('', x, 277, 375, true, 32, blue, 182);
      if (i === 2) {
        const bend = 30 + 20 * Math.sin(2 * t);
        const arm = Array.from({ length: 24 }, (_, j) => [
          x - 24 + bend * (j / 23) ** 2,
          246 - (46 * j) / 23,
        ]);
        path(arm, blue, 7);
        g.ellipse(...arm.at(-1), 8, 8, orange);
        g.rect(x - 40, 246, 32, 5, ink);
      } else icon(symbol, x, 226, t, 0.6);
      text(label, x, 277, 32, blue, '600');
      math(eq, x, 329, 34);
      if (i < 3)
        arrow(
          [
            [x + 188, 277],
            [x + 276, 277],
          ],
          (t - 0.34 * i - 0.14) / 0.32,
        );
    });
  });
  // Show the same controller acting at consecutive times. The middle
  // state receives both its own loss and the future loss through F_k.
  reveal(1.1, () => {
    arrow(
      [
        [727, 368],
        [727, 393],
        [260, 393],
        [260, 368],
      ],
      (t - 1.1) / 0.95,
    );
    g.rect(382, 378, 223, 31, 'white');
    text('State feedback', 493, 394, 26, gray);
  });
  const xs = [359, 960, 1561];
  xs.forEach((x, j) => {
    reveal(1.35 + 0.52 * j, () => {
      node('', x, 476, 175, true, 30, blue, 86);
      math(['previous', 'current', 'next'][j], x, 476, 43);
      if (j < 2) {
        arrow(
          [
            [x + 88, 476],
            [x + 509, 476],
          ],
          (t - 1.55 - j * 0.52) / 0.5,
        );
        math(j ? 'stepRight' : 'stepLeft', x + 300, 426, 36);
      }
    });
    const start = [8.8, 7.4, 6.3][j];
    reveal(start, () => {
      math(['lambdaLeft', 'lambdaCenter', 'lambdaRight'][j], x, 614, 41);
      if (j > 0) {
        arrow(
          [
            [x - 95, 614],
            [x - 500, 614],
          ],
          (t - start) / 1.1,
          orange,
          true,
        );
        math(j === 2 ? 'stateFlow' : 'priorFlow', x - 300, 562, 32);
      }
    });
  });
  reveal(4.7, () => {
    math('lossInput', 866, 553, 32);
    arrow(
      [
        [960, 520],
        [960, 577],
      ],
      (t - 4.7) / 0.65,
      orange,
      true,
    );
  });
  path(
    [
      [75, 671],
      [1845, 671],
    ],
    line,
    2,
  );
  const [start, title, eq, caption] = [
    [
      0,
      'Loss along the trajectory',
      'cost',
      'The tracking loss accumulates weighted tip errors over the rollout.',
    ],
    [
      2.45,
      'One step of the closed loop',
      'closedStep',
      'Each step advances configuration, velocity and the integral of the feedback error.',
    ],
    [
      4.7,
      'Local contribution from tip kinematics',
      'localLoss',
      'The transposed tip Jacobian maps each position error gradient to configuration space.',
    ],
    [
      6.6,
      'Propagating loss through earlier states',
      'reverseStep',
      'Each state affects its own tracking error and all later errors through the closed loop.',
    ],
    [
      10.1,
      'Contributions from the shared feedback gains',
      'gainSum',
      'The same gains affect every transition. Sum their contributions over the rollout.',
    ],
    [
      13,
      'Update of the PID gains',
      'gains',
      'Gradient descent updates the proportional, integral and derivative gains.',
    ],
  ]
    .filter(([time]) => t >= time)
    .at(-1);
  reveal(start, () => {
    roman(title, 960, 735, 44, ink);
    math(eq, 960, 847, eq === 'gainSum' ? 46 : 48);
    if (t < 4.65) math('phi', 960, 595, 41);
  });
  note(caption);
}
