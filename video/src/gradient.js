import { blue, ink, gray, orange, sat, paper } from './drawing.js';
import { armView } from './motion.js';
import motion from '../assets/motion.json';

export function gradient(g, t) {
  const { text, roman, math, node, layer, arrow, icon, path, note } = g;
  const reveal = (start, draw) => layer(sat((t - start) / 0.32), 0, 0, draw);
  const blocks = [
    ['Feedback control', 'gains'],
    ['Soft robot dynamics', 'arm'],
    ['Tip kinematics', 'tip'],
    ['Tracking loss', 'loss'],
  ];
  const xs = [260, 727, 1194, 1661];
  blocks.forEach(([label, symbol], i) => {
    const x = xs[i];
    reveal(0.29 * i, () => {
      const back = t >= [10.1, 6.6, 5.4, 4.55][i];
      node('', x, 268, 375, true, 32, back ? orange : blue, 152);
      if (i === 2) {
        const bend = 30 + 20 * Math.sin(2 * t);
        const arm = Array.from({ length: 24 }, (_, j) => [
          x - 24 + bend * (j / 23) ** 2,
          269 - (59 * j) / 23,
        ]);
        path(arm, blue, 9);
        g.ellipse(...arm.at(-1), 9, 9, orange);
        g.rect(x - 40, 269, 32, 6, ink);
      } else icon(symbol, x, 240, t, 0.82);
      text(label, x, 308, 32, ink, '600');
      if (i < 3) {
        arrow(
          [
            [x + 188, 252],
            [x + 276, 252],
          ],
          (t - 0.29 * i - 0.14) / 0.32,
        );
        const start = [9.3, 5.75, 4.65][i];
        reveal(start, () =>
          arrow(
            [
              [x + 276, 290],
              [x + 188, 290],
            ],
            (t - start) / 0.7,
            orange,
            true,
          ),
        );
      }
    });
  });
  reveal(1, () => {
    arrow(
      [
        [727, 344],
        [727, 380],
        [260, 380],
        [260, 344],
      ],
      (t - 1) / 0.9,
    );
    g.rect(382, 364, 223, 32, paper);
    text('State feedback', 493, 380, 26, gray);
  });

  // Consecutive samples from the same closed-loop response. A local loss
  // contributes to each adjoint together with the propagated future gradient.
  const { body, target } = motion.gain;
  xs.forEach((x, i) => {
    const start = 1.25 + i * 0.73;
    reveal(start, () => {
      const frame = Math.max(0, 5 * i - Math.round(5 * (1 - sat((t - start) / 0.53))));
      text(frame * 20 + ' ms', x, 434, 30, gray);
      const error = armView(g, body[frame], target, x, 481, 1.68, true);
      text(error.toFixed(1) + ' mm', x, 695, 35, ink, '600');
      if (i < 3)
        arrow(
          [
            [x + 107, 562],
            [xs[i + 1] - 105, 562],
          ],
          (t - start - 0.16) / 0.57,
        );
    });
    reveal(5.2 + 0.12 * i, () => {
      arrow(
        [
          [x, 723],
          [x, 766],
        ],
        (t - 5.2 - 0.12 * i) / 0.56,
        orange,
        true,
      );
      g.ellipse(x, 789, 22, 22, orange);
      g.ellipse(x, 789, 19, 19, paper);
      if (i < 3) text('+', x, 788, 34, ink);
      else g.ellipse(x, 789, 6, 6, orange);
    });
    const back = 6.5 + (3 - i) * 1.06;
    if (i > 0)
      reveal(back, () =>
        arrow(
          [
            [x - 23, 789],
            [xs[i - 1] + 24, 789],
          ],
          (t - back) / 1.04,
          orange,
          true,
        ),
      );
  });
  const [start, title, caption] = [
    [
      0,
      'Tip position error',
      'The controller uses the robot state to compute the next control input.',
    ],
    [
      4.55,
      'Local loss gradients',
      'Tip kinematics map the loss gradient back to the robot configuration.',
    ],
    [
      6.5,
      'Gradient through earlier states',
      'Each state affects the current tip error and future errors through the dynamics.',
    ],
    [
      9.9,
      'Gradient with respect to the PID gains',
      'Each control step contributes to the gradient of the shared gains.',
    ],
    [12.1, '', 'Gradient descent updates the proportional, integral and derivative gains.'],
  ]
    .filter(([time]) => t >= time)
    .at(-1);
  reveal(start, () => {
    if (title) roman(title, 960, 884, 46, ink);
    else math('gains', 960, 880, 48);
  });
  note(caption);
}
