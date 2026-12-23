import { blue, orange, phase } from './drawing.js';
import D from '../assets/curves.json';
import { gradient } from './animate_pid_gradients.js';

export function gains(g, t) {
  const { roman, chart, note, header } = g;
  header(
    'Application Case Studies     /     Control gain optimization',
    'Differentiation through closed-loop dynamics',
  );
  if (t < 15) return gradient(g, t);
  const u = t - 15,
    j = phase(u, [2.5, 5, 7.5, 10]),
    step = D.gain.steps[j];
  roman('Initial gains', 333, 232, 43);
  roman('Iteration ' + step, 872, 232, 43, blue);
  g.math('logloss', 1560, 328, 38);
  const losses = D.gain.loss.map((x) => Math.log10(x));
  chart({
    x: 1260,
    y: 374,
    w: 530,
    h: 333,
    title: 'Trajectory loss',
    xt: [0, 20, 40, 60, 80, 99],
    yt: [-4, -3, -2, -1],
    label: 'Optimization iteration',
    lines: [[losses, orange]],
    until: step,
    cursor: true,
  });
  g.math('gain' + step, 1524, 868, 51);
  note(
    j === 4
      ? 'The optimized controller settles in 455 ms.'
      : 'The gain updates reduce the tracking loss and shorten the settling time.',
  );
}
