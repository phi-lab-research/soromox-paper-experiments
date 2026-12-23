import { evaluationSeconds } from './timeline.js';
// The operation sequence is schematic. Only the latency bars encode measurements.
import { blue, gray, ink, line, sat } from './drawing.js';
import data from '../../paper_results/secIV_model_evaluation/data/pcs_dynamics_jit_and_cuda_graph_3975wx_rtx3090.json';

export function evaluation(g, t) {
  const { layer, path, rect, ellipse, text, roman, arrow, math, header, note } = g;
  const warp = t >= evaluationSeconds;
  const u = t % evaluationSeconds;
  const { median_us: times, speedup } = warp ? data.capture : data.jit;
  const ease = (v) => sat(v) ** 2 * (3 - 2 * sat(v));
  const group = ease((u - 3.1) / 1.35);
  const repeat = Math.max(0, u - 4.45);
  const pass = u < 4.45 ? sat(u / 3) : (repeat % 1.65) / 1.65;
  header('Computational Capabilities and Performance', 'Accelerating Repeated Model Evaluations');
  roman('Spatial PCS dynamics', 340, 266, 46);
  g.layer(1, 268, 680, () => g.rod(1, 0.56 - 0.43 * Math.cos(1.8 * t)));
  math('state', 320, 760, 49);
  arrow(
    [
      [320, 801],
      [320, 847],
    ],
    1,
  );
  math('terms', 320, 892, 47);
  path(
    [
      [640, 218],
      [640, 906],
    ],
    line,
    2,
  );
  layer(sat(Math.min(u, evaluationSeconds - u) / 0.3), 0, 0, () => {
    roman(warp ? 'CUDA graph capture' : 'Just-in-time compilation', 1240, 233, 50);
    text(warp ? 'Warp on the GPU' : 'JAX on the CPU', 1240, 296, 31, gray);
    if (!warp) {
      // Trace the data dependencies, then close the executable around them.
      const columns = [[0], [-1, 1], [-1, 1], [-1, 0, 1]];
      const point = (i, j) => [820 + i * 267, 435 + columns[i][j] * 54];
      // Group local transforms and velocities into a compiled region.
      layer(group, 0, 0, () => rect(1030, 360, 380, 150, '#e9f4fa', 7));
      columns.slice(1).forEach((col, i) =>
        col.forEach((_, j) => {
          columns[i].forEach((_, k) => {
            if (i === 1 && j === 0 && k === 1) return;
            const a = point(i, k),
              b = point(i + 1, j),
              v = sat(pass * 3 - i);
            path([a, b], line, 3);
            path([a, [a[0] + 267 * v, a[1] + (b[1] - a[1]) * v]], blue, 4);
          });
        }),
      );
      columns.forEach((col, i) =>
        col.forEach((_, j) => {
          const a = point(i, j);
          ellipse(...a, 14, 14, pass * 3 >= i ? blue : '#b7cbd7');
          ellipse(...a, 6, 6, 'white');
        }),
      );
      ['State', 'Local transforms', 'Velocities', 'Dynamics terms'].forEach((v, i) =>
        text(v, 820 + 267 * i, 561, 28, ink),
      );
    } else {
      // Two actual launches: local spatial operators and the chain sweep.
      const x = 905,
        gap = 420 * (1 - group);
      for (const [i, label] of ['CPU', 'GPU'].entries()) text(label, 782, 393 + 108 * i, 31, gray);
      path(
        [
          [860, 445],
          [1780, 445],
        ],
        line,
        2,
      );
      const blocks = [
        ['Local operators', x + 62, 288],
        ['Chain sweep', x + 367 + gap * 0.45, 280],
      ];
      blocks.forEach(([s, a, w], i) => {
        layer(i ? 1 - group : 1, 0, 0, () => {
          const start = a - 62;
          rect(start, 371, 98, 42, pass >= i / 2 ? blue : line, 3);
          arrow(
            [
              [start + 49, 413],
              [a + 20, 464],
            ],
            sat((pass - i / 2) * 8),
          );
        });
        rect(a, 469, w, 62, pass >= i / 2 ? '#e1eff6' : '#f1f3f5', 3);
        rect(a, 469, w * sat((pass - i / 2) * 2), 5, blue);
        text(s, a + w / 2, 503, 29, ink);
      });
      layer(group, 0, 0, () => text('One graph launch', 1144, 392, 29, blue));
    }
    const x = warp ? 944 : 753,
      y = warp ? 454 : 346,
      width = warp ? 630 : 946,
      height = warp ? 92 : 178;
    for (const sign of [-1, 1]) {
      const a = x + width / 2,
        b = a + (sign * width) / 2;
      const grow = (r) => a + (b - a) * sat(r);
      path(
        [
          [a, y],
          [grow(group * 3), y],
          [grow(group * 3), y + height * sat(group * 3 - 1)],
          [grow(Math.min(group * 3, 3 - group * 3)), y + height * sat(group * 3 - 1)],
        ],
        blue,
        3,
      );
    }
    text(
      warp
        ? u < 3.1
          ? 'Submit each kernel separately'
          : u < 4.45
            ? 'Capture the kernel sequence'
            : 'Replay the graph for each new state'
        : u < 3.1
          ? 'Trace the operations for one state'
          : u < 4.45
            ? 'Optimize and compile the graph'
            : 'Reuse the compiled function for each new state',
      1250,
      632,
      35,
      blue,
    );
    layer(ease((u - 5) / 0.5), 0, 0, () => {
      text('Median time per evaluation', 717, 712, 32, gray, '500', 'left');
      const labels = warp
        ? ['Individual launches', 'Graph replay']
        : ['Eager execution', 'JIT compiled'];
      times.forEach((v, i) => {
        const y = 796 + i * 84;
        const show = ease((u - 5.35 - i * 1.05) / 0.85);
        text(labels[i], 717, y, 32, ink, '500', 'left');
        rect(1040, y - 15, (539 * show * v) / times[0], 30, i ? blue : '#879cab', 2);
        layer(show, 0, 0, () =>
          text(v.toFixed(1) + ' μs', 1806, y, 36, i ? blue : ink, '500', 'right'),
        );
      });
      layer(ease((u - 7.6) / 0.6), 0, 0, () =>
        roman(speedup.toFixed(2) + '× speedup', 1596, 710, 46, blue),
      );
    });
  });
  note(
    warp
      ? 'Graph replay reduces the CPU work required to launch the same GPU kernels.'
      : 'A single compiled call replaces repeated dispatch of individual operations.',
  );
}
