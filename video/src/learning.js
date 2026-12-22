import { blue, orange, gray, ink, sat, line } from './drawing.js';
import D from '../assets/curves.json';
import {
  returnLevel,
  minutesToReturn,
} from '../../paper_results/secVg_parallel_rl/code/video_return.js';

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
  const times = lines.map(([series]) => minutesToReturn(series));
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
        flow(
          [
            'Policy',
            'Parallel GPU|simulations',
            'Reward|calculation',
            'Rollout|buffer',
            'PPO update',
          ],
          t,
          {
            y: 289,
            h: 202,
            x: 70,
            width: 1780,
            gap: 78,
            size: 32,
            icons: ['network', 'lanes', 'reward', 'paths', 'update'],
            loop: 'Updated policy',
            period: 1.35,
          },
        );
        note('An intermediate policy generates trajectories in parallel for the next PPO update.');
      } else note('The trained policy tracks a different moving target in each environment.');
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
      text('Time to a mean return of ' + returnLevel, 1252, 205, 34, ink, '600', 'left');
      legendAt(1252, 260);
      times.forEach((minutes, i) =>
        text(Math.round(minutes) + ' min', 1815, 260 + 53 * i, 32, lines[i][1], '600', 'right'),
      );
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
      const y = axes.y + (axes.h * (120 - returnLevel)) / 180;
      const x = axes.x + (axes.w * times[2]) / 20;
      path(
        [
          [axes.x, y],
          [x, y],
        ],
        gray,
        2.5,
        [9, 7],
      );
      if (clock >= times[2]) g.ellipse(x, y, 9, 9, orange);
      note(
        'With GPU parallelization, SoRoMoX reaches a mean return of ' +
          returnLevel +
          ' about ' +
          Math.round(times[1] / times[2]) +
          '× faster than on the CPU.',
      );
      return;
    }
    header(
      'Application Case Studies     /     Parallel Reinforcement Learning',
      'Total training time for each policy',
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
