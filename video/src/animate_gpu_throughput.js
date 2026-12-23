import { blue, sat } from './drawing.js';
import D from '../assets/curves.json';

export function parallel(g, t) {
  const { roman, chart, note, layer, header } = g;
  header('Computational Capabilities and Performance', 'Parallel simulation on the GPU');
  const a = Math.min(10, Math.max(0, (t - 3.6) / 1.05));
  const k = Math.floor(a);
  // Pause at each measured point. Hide the readout between samples.
  const step = a - k;
  const move = sat((step - 0.68) / 0.32);
  const opacity = k === 10 ? 1 : sat(Math.min(k === 0 ? 1 : step / 0.12, (0.68 - step) / 0.12));
  chart({
    x: 1136,
    y: 334,
    w: 654,
    h: 372,
    title: 'Relative aggregate throughput',
    xt: [0, 2, 4, 6, 8, 10],
    format: (i) => String(2 ** i),
    yt: [0, 200, 400, 600, 800],
    label: 'Parallel rollouts',
    lines: [[D.throughput, blue]],
    until: k + move,
  });
  layer(opacity, 0, 0, () => roman(D.throughput[k].toFixed(1) + '×', 1468, 878, 85, blue));
  note('The GVS benchmark compares aggregate throughput with a single GPU rollout.');
}
