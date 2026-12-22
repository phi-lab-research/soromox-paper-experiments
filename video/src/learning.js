import { blue, orange, gray, ink, sat, line } from './drawing.js';
import D from '../assets/curves.json';
import { armView } from './motion.js';
import motion from '../assets/motion.json';

function rollouts(g, t) {
  const step = Math.floor(60 * sat((t - 0.45) / 6.05));
  motion.rollouts.forEach(({ body, target, reward }, i) => {
    const x = 285.75 + 449.5 * i;
    armView(g, body[step], target[step], x, 750, 0.77);
    const y = (value) => 851 - 45 * value;
    g.path(
      [
        [x - 164, y(0)],
        [x + 164, y(0)],
      ],
      line,
      3,
    );
    const samples = reward.slice(0, step).map((r, k) => [x - 164 + (328 * k) / 59, y(r)]);
    if (step > 1) g.path(samples, blue, 4);
    if (step) g.ellipse(...samples.at(-1), 6, 6, blue);
    g.text(step ? 'Reward  ' + reward[step - 1].toFixed(2) : 'Reward', x, 920, 30, blue);
  });
}

export function learning(g) {
  const { header, flow, text, roman, chart, legend, note, path, layer } = g;
  const baseline = D.learning['PyElastica (CPU, 2 envs)'];
  const cpu = D.learning['SoRoMoX (CPU, 2 envs)'];
  const gpu = D.learning['SoRoMoX (RTX 4070, 512 envs)'];
  const lines = [
    [baseline, gray, [10, 7]],
    [cpu, blue, [10, 7]],
    [gpu, orange],
  ];
  const legendAt = (x, y) => {
    legend('PyElastica CPU', x, y, gray, [10, 7]);
    legend('SoRoMoX CPU', x, y + 53, blue, [10, 7]);
    legend('SoRoMoX GPU', x, y + 106, orange);
  };
  return (t) => {
    if (t < 15) {
      header(
        'Application Case Studies     /     Parallel Reinforcement Learning',
        'Policy optimization with parallel rollouts',
      );
      if (t < 7) {
        flow(['Policy', 'Parallel GPU|simulations', 'Trajectories|and rewards', 'PPO update'], t, {
          y: 295,
          h: 208,
          size: 32,
          icons: ['network', 'population', 'paths', 'update'],
          loop: 'Updated policy',
          period: 1.55,
        });
        layer(sat(t * 3), 0, 0, () => rollouts(g, t));
        note('The policy earns a reward bonus when the tip is within 1 cm of its target.');
      } else note('Each arm tracks a moving target with the same policy.');
      return;
    }
    if (t < 35) {
      const u = t - 15,
        k = Math.floor(u / 4),
        minutes = D.minutes[k];
      // Advance the pencil between snapshots. Keep the training clock fixed
      // while each checkpoint follows the same seven-second target motion.
      const v = sat((u % 4) / 0.48);
      const a = k === 0 ? 0 : D.minutes[k - 1];
      const clock = a + (minutes - a) * v;
      header(
        'Application Case Studies     /     Parallel Reinforcement Learning',
        'Policy replays and training progress',
      );
      roman('SoRoMoX CPU', 321, 274, 45, blue);
      roman('SoRoMoX GPU', 839, 274, 45, '#be3914');
      path(
        [
          [580, 336],
          [580, 740],
        ],
        line,
        3,
      );
      text('Wall-clock time', 580, 812, 34, gray);
      roman(Math.round(clock) + ' min', 580, 891, 62, ink);
      legendAt(1252, 260);
      const axes = {
        x: 1252,
        y: 481,
        w: 563,
        h: 342,
        title: 'Mean episode return',
        label: 'Wall-clock time (min)',
        xt: [0, 5, 10, 15, 20],
        yt: [-60, 0, 60, 120],
        lines,
      };
      layer(0.22, 0, 0, () => chart(axes));
      chart({ ...axes, until: clock, cursor: true });
      note(
        'With parallel GPU simulation, the mean episode return becomes positive within 20 minutes.',
      );
      return;
    }
    header(
      'Application Case Studies     /     Parallel Reinforcement Learning',
      'Wall-clock time for policy training',
    );
    const a = sat((t - 35) / 2.45);
    chart({
      x: 164,
      y: 310,
      w: 1030,
      h: 481,
      title: 'Mean episode return',
      label: 'Wall-clock time (min)',
      xt: [0, 100, 200, 300, 400, 500, 600, 700],
      yt: [-60, 0, 60, 120],
      lines,
      until: 20 + 680 * a,
    });
    legendAt(1348, 323);
    layer(sat(t - 36), 0, 0, () => {
      roman('Up to 8×', 1542, 628, 92, blue);
      text('faster policy training', 1542, 720, 42);
    });
    note(
      'GPU training with SoRoMoX takes about 51 minutes versus 7 hours with PyElastica on the CPU.',
    );
  };
}
