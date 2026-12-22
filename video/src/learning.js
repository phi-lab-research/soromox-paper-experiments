import { blue, orange, gray, ink, sat, line } from './drawing.js';
import D from '../assets/curves.json';
export function learning({ header, flow, text, roman, chart, legend, note, path, layer }) {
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
        flow(['Policy', 'Parallel robot|simulations', 'Trajectories', 'PPO update'], t, {
          y: 410,
          h: 208,
          size: 32,
          icons: ['network', 'population', 'paths', 'update'],
          loop: 'Updated policy',
          period: 1.1,
        });
        layer(sat(t - 2), 0, 0, () =>
          roman('Tendon forces control the tip of a continuum arm.', 960, 787, 53),
        );
        note('Batched dynamics generate training trajectories in parallel on the GPU.');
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
        'Policy behavior at matched training budgets',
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
      note('Checkpoint replays use new runs matched by estimated policy updates.');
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
