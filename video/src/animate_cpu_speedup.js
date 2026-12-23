import { blue, ink, orange, sat } from './drawing.js';
import D from '../assets/curves.json';
import { evaluationSeconds } from './timeline.js';
import { evaluation } from './animate_jit_and_cuda_graph.js';

export function compile(g, t) {
  const { text, roman, legend, rect, note, header } = g;
  if (t < 2 * evaluationSeconds) return evaluation(g, t);
  header('Computational Capabilities and Performance', 'Sequential simulation on the CPU');
  let u = t - 2 * evaluationSeconds,
    j = Math.min(3, Math.floor(u / 3));
  legend('SoRoSim', 185, 938, blue, [12, 8]);
  legend('SoRoMoX', 501, 938, orange);
  roman('Speedup relative to SoRoSim', 1354, 276, 49);
  const maxSpeedup = Math.max(...D.cpu_speedup);
  D.cpu_speedup.forEach((n, i) => {
    const y = 390 + i * 143,
      a = sat((u - 3 * i) / 1.1);
    text(
      ['Planar PCS', 'Spatial PCS', 'Complex GVS', 'Tendon-driven GVS'][i],
      949,
      y,
      36,
      j === i ? blue : ink,
      '500',
      'left',
    );
    rect(949, y + 36, 716, 26, '#e8edf0');
    rect(949, y + 36, (716 * n * a) / maxSpeedup, 26, j === i ? blue : '#82a9bf');
    if (a > 0) text(n.toFixed(1) + '×', 1796, y + 49, 40, ink, '500', 'right');
  });
  note(
    `SoRoMoX simulates the planar PCS model ${D.cpu_speedup[0].toFixed(1)} times faster than SoRoSim.`,
  );
}
