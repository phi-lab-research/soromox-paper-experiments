// Figure 1. Keep model geometry fixed while the two outer sectors unfold.
import { ink, gray, blue, orange, sat } from './drawing.js';
const pi = Math.PI,
  teal = '#08795f',
  charcoal = '#34383d';
const ease = (v) => sat(v) ** 2 * (3 - 2 * sat(v));
const curve = (fn, end = 1) => Array.from({ length: 65 }, (_, i) => fn((i * end) / 64));

export function overview(g) {
  const { layer, ellipse, path, rect, sector, text, roman, logo, arrow } = g;
  const dot = (x, y, r, color) => ellipse(x, y, r, r, color);
  function arm(type, bend, scale = 1) {
    const r = scale * 9;
    let x = 0,
      y = 0;
    ellipse(0, scale * 5, 35 * scale, 5 * scale, '#14243516');
    rect(-22 * scale, -10 * scale, 44 * scale, 14 * scale, charcoal, 4);
    const points = [[x, y - 6 * scale]];
    for (let j = 0; j < 48; j++) {
      const s = (j + 0.5) / 48;
      const angle =
        bend *
        [
          s < 0.5 ? 0 : 1.04,
          s < 0.5 ? 1.82 * s : 0.91 - 1.02 * (s - 0.5),
          0.32 * (1 - Math.cos(pi * s)) - 0.78 * Math.sin(2 * pi * s),
        ][type];
      x += Math.sin(angle) * 2.13 * scale;
      y -= Math.cos(angle) * 2.13 * scale;
      points.push([x, y - 6 * scale]);
    }
    path(points, orange, 2 * r);
    dot(...points.at(-1), r, orange);
    if (type === 0) {
      dot(...points[24], r * 1.22, charcoal);
      dot(...points[24], r * 0.49, '#d4d9dc');
    } else if (type === 1) path(points.slice(23, 26), charcoal, 2 * r + 0.8);
  }
  function icon(i, u) {
    const f = ease(u / 1.05);
    const axis = (fn) => path(curve(fn, f), teal, 5);
    if (i === 0) {
      // Marker residuals approach zero as the fitted backbone bends.
      const p = (s, a) => [-41 + 78 * s, 28 - 53 * s * s * a];
      path(
        curve((s) => p(s, 0.2 + 0.8 * f)),
        orange,
        8,
      );
      for (let s of [0.15, 0.45, 0.73, 1]) {
        const a = p(s, 1);
        path([p(s, 0.2 + 0.8 * f), a], gray, 2);
        dot(...a, 7, '#FFBC42');
        dot(...a, 3, 'white');
      }
    } else if (i === 1) {
      const ref = (s) => [48 * Math.cos(2 * pi * s), 25 * Math.sin(4 * pi * s)];
      path(curve(ref), '#88a69d', 3, [5, 4]);
      axis(ref);
      dot(...ref(f + Math.max(u - 1.05, 0) * 0.33), 8, orange);
    } else if (i === 2) {
      const response = (s, w) => [96 * s - 48, 56 * Math.cos(9 * s) * Math.exp(-w * s) - 19];
      path(
        [
          [-50, -19],
          [51, -19],
        ],
        gray,
        2,
        [5, 5],
      );
      path(
        curve((s) => response(s, 1.7)),
        '#91afa5',
        3,
      );
      axis((s) => response(s, 7));
    } else if (i === 3) {
      // The tip reaches the wall and then stays in contact as the load rises.
      const touch = ease(u / 0.6);
      const load = ease((u - 0.6) / 0.72);
      const x = -14 + 30 * touch;
      rect(23, -25, 12, 64, '#7B2CBF', 1);
      rect(-53, 31, 34, 8, charcoal, 2);
      path(
        curve((s) => [-36 + (x + 36) * s * s, 31 - 44 * s]),
        orange,
        14,
      );
      dot(x, -13, 7, orange);
      if (load > 0) {
        const end = 11 - 53 * load;
        path(
          [
            [11, -13],
            [end, -13],
          ],
          teal,
          5,
        );
        path(
          [
            [end + 9, -21],
            [end, -13],
            [end + 9, -5],
          ],
          teal,
          4,
        );
        path(
          [
            [-45, -26],
            [-45, 0],
          ],
          teal,
          2,
          [4, 3],
        );
        text('5 N', -17, -39, 23, teal, '600');
      }
    } else if (i === 4) {
      const track = (s, v) => [-42 + s * 77, 25 - 45 * s + v * Math.sin(pi * s)];
      for (let v of [-27, -9, 13, 34])
        path(
          curve((s) => track(s, v)),
          '#99b5ac',
          3,
        );
      axis((s) => track(s, 13));
      rect(26, -29, 18, 18, orange, 2);
      dot(-42, 25, 6, teal);
    } else {
      // Rollouts feed a shared policy update.
      for (let j = 0; j < 3; j++) {
        const x = (j - 1) * 35;
        path(
          [
            [x, -17],
            [x, 9],
            [0, 9],
            [0, 23],
          ],
          teal,
          3,
        );
        layer(ease(u * 3 - j * 0.45), x, -12, () =>
          arm(2, 0.58 + 0.2 * Math.cos(j * 2 + u * 3), 0.32),
        );
      }
      rect(-21, 20, 42, 16, teal, 3);
    }
  }
  function capability(i, u) {
    const p = ease(u / 0.9);
    if (i === 0) {
      for (let s of [-1, 1])
        path(
          [
            [-38, 0],
            [0, s * 20],
            [38, 0],
          ],
          blue,
          3,
        );
      for (let a of [
        [-38, 0],
        [0, -20],
        [0, 20],
        [38, 0],
      ])
        dot(...a, 7, blue);
      for (let s of [-1, 1])
        path(
          [
            [-55, 0],
            [-55, 36 * p],
            [55 * p, 36 * p],
            [55 * p, 0],
          ].map(([x, y]) => [x, s * y]),
          blue,
          3,
        );
    } else if (i === 1) {
      arrow(
        [
          [-51, -11],
          [48, -11],
        ],
        1,
        blue,
      );
      for (let x of [-45, -8, 27]) dot(x, -11, 6, blue);
      arrow(
        [
          [47, 1],
          [47, 23],
          [-49, 23],
        ],
        p,
        orange,
      );
    } else {
      for (let k = 0; k < 5; k++)
        layer(ease(u * 3 - 0.4 * k), (k - 2) * 28, 27, () =>
          arm(2, 0.55 + 0.3 * Math.sin(3 * u + k), 0.46),
        );
    }
  }
  return (t) => {
    const stage = (delay, x, y, draw) => {
      const a = ease((t - delay) / 0.45);
      layer(a, x, y + 12 * (1 - a), () => draw(t - delay));
    };
    logo('soromox', 355, 190, 365, 230);
    roman('Soft Robot Models in JAX', 370, 370, 51);
    path(
      [
        [94, 439],
        [646, 439],
      ],
      '#c5cfd6',
      2,
    );
    const events = [0.2, 2.8, 5.5];
    const labels = [
      ['Models', 'Articulated and continuum soft robots', ink],
      ['Capabilities', 'JIT Compilation, Automatic Differentiation,|and GPU Parallelization', blue],
      ['Applications', 'Control, optimization, and learning', teal],
    ];
    labels.forEach(([title, sub, col], i) =>
      stage(events[i], 100, 545 + i * 167, () => {
        rect(0, -25, 6, 86, col);
        text(title, 30, 0, 43, col, 'roman', 'left');
        sub.split('|').forEach((v, j) => text(v, 30, 49 + j * 38, 31, gray, '500', 'left'));
      }),
    );
    layer(1, 1290, 538, () => {
      const R = 512,
        split = 0.11 * pi;
      const lower = ease((t - 2.8) / 0.85);
      const upper = ease((t - 5.5) / 1.05);
      if (lower > 0) sector(0, 0, R, split, split + lower * (pi - 2 * split), '#e5f1f8');
      if (upper > 0) sector(0, 0, R, pi - split, pi - split + upper * (pi + 2 * split), '#f1f7f5');
      dot(0, 0, 245, 'white');
      dot(0, 0, 238, '#e7eaed');
      roman('Models', 0, -166, 50);
      ['Articulated|Soft Robot', 'PCS|Continuum|Soft Robot', 'GVS|Continuum|Soft Robot'].forEach(
        (s, i) => {
          stage(0.21 + i * 0.4, 143 * (i - 1), 21, (u) => {
            layer(1, i === 0 ? -12 : 0, 0, () => arm(i, 0.53 + 0.32 * Math.sin(u * 2.3 + i), 1.3));
            s.split('|').forEach((line, j) =>
              text(line, 0, 42 + j * 29, 25, ink, j === 0 ? '600' : '500'),
            );
          });
        },
      );
      [
        ['Just-in-Time|Compilation', -268, 219],
        ['Automatic|Differentiation', 0, 333],
        ['GPU|Parallelization', 268, 219],
      ].forEach(([s, x, y], i) => {
        stage(3.17 + 0.45 * i, x, y, (u) => {
          capability(i, u);
          s.split('|').forEach((line, j) => text(line, 0, 69 + 34 * j, 30, blue));
        });
      });
      [
        ['Gradient-Based|System Identification', -374, -7],
        ['Model-Based|Control', -319, -215],
        ['Control Gain|Optimization', -125, -369],
        ['Safety-Constrained|Control', 125, -369],
        ['Sampling-Based|Model Predictive|Control', 319, -215],
        ['Parallelized RL', 374, -7],
      ].forEach(([s, x, y], i) => {
        stage(5.72 + 0.44 * i, x, y - 29, (u) => {
          icon(i, u);
          s.split('|').forEach((line, j) =>
            text(line, 0, 64 + 32 * j, i === 0 || i === 3 ? 25 : 28, teal),
          );
        });
      });
    });
  };
}
