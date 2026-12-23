// Small schematics use the same origin and visual scale throughout the film.
export function symbol(draw, kind, t) {
  const { path, ellipse, rect, blue, orange, green, ink, gray, gold, purple } = draw;
  const dot = (x, y, r, c) => ellipse(x, y, r, r, c);
  const sample = (f, end = 1) => Array.from({ length: 41 }, (_, i) => f((end * i) / 40));
  const progress = Math.min(1, Math.max(0, t));
  const arm = (x, bend, scale = 1) => {
    const spine = sample((s) => [
      x + bend * s * s * scale,
      scale * (39 - 75 * s + (9 * s * s * Math.abs(bend)) / 38),
    ]);
    path(spine, orange, 16 * scale);
    dot(...spine.at(-1), 8 * scale, orange);
    rect(x - 21 * scale, 33 * scale, 42 * scale, 11 * scale, ink, 3);
  };
  const signal = 0.5 + 0.5 * Math.sin(t * 2.7);
  switch (kind) {
    case 'arm':
      arm(-12, 10 + 29 * signal);
      break;
    case 'population':
      [-45, 0, 45].forEach((x, j) => arm(x, 28 * Math.sin(t * 2 + j), 0.72));
      break;
    case 'gains':
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++)
          rect(-31 + 22 * i, -31 + 22 * j, 18, 18, i === j ? orange : '#dbe5ea', 1);
      }
      for (const sign of [-1, 1])
        path(
          [
            [sign * 35, -38],
            [sign * 44, -38],
            [sign * 44, 38],
            [sign * 35, 38],
          ],
          ink,
          3,
        );
      break;
    case 'configuration':
      for (let i = 0; i < 5; i++) {
        const x = (i - 2) * 21;
        path(
          [
            [x, 36],
            [x, -32 * Math.cos(i * 2 + t)],
          ],
          blue,
          11,
        );
      }
      path(
        [
          [-57, 36],
          [57, 36],
        ],
        ink,
        3,
      );
      break;
    case 'parameters':
      [0.65, 0.24, 0.85].forEach((f, i) => {
        const y = 28 * (i - 1);
        path(
          [
            [-51, y],
            [51, y],
          ],
          gray,
          3,
        );
        dot((f - 0.5) * 90 * progress, y, 8, blue);
      });
      break;
    case 'feedback':
      path(
        [
          [-52, -14],
          [50, -14],
          [50, 27],
          [-35, 27],
          [-35, -14],
        ],
        blue,
        4,
      );
      rect(-9, -32, 41, 36, blue, 3);
      dot(-35, -14, 12, ink);
      dot(-35, -14, 9, 'white');
      path(
        [
          [-40, -14],
          [-30, -14],
        ],
        ink,
        2,
      );
      path(
        [
          [-35, -19],
          [-35, -9],
        ],
        ink,
        2,
      );
      path(
        [
          [8, 20],
          [-5, 27],
          [8, 34],
        ],
        blue,
        4,
      );
      break;
    case 'reference':
      path(
        sample((s) => [56 * Math.cos(6.283 * s), 28 * Math.sin(12.566 * s)]),
        green,
        4,
      );
      dot(56 * Math.cos(t * 2), 28 * Math.sin(t * 4), 7, green);
      break;
    case 'constraint': {
      const f = Math.min(1, 2 * t);
      rect(23, -39, 16, 80, purple, 2);
      arm(-20, 36 * f);
      if (f === 1) {
        const x = 11 - 41 * Math.min(1, 2 * t - 1);
        path(
          [
            [13, -28],
            [x, -28],
            [x + 8, -36],
            [x, -28],
            [x + 8, -20],
          ],
          purple,
          4,
        );
        path(
          [
            [-32, -39],
            [-32, -14],
          ],
          purple,
          2,
          [4, 3],
        );
      }
      break;
    }
    case 'forces':
      for (const x of [-33, 0, 33]) {
        const y = -14 - 20 * Math.cos(x / 25 + t) ** 2;
        path(
          [
            [x, 34],
            [x, y],
            [x - 9, y + 12],
            [x, y],
            [x + 9, y + 12],
          ],
          blue,
          4,
        );
      }
      break;
    case 'markers':
    case 'fit': {
      const curve = (s, a) => [-48 + 93 * s, 33 - 68 * s * s * a];
      const f = kind === 'fit' ? 0.52 + 0.34 * progress : 0.71;
      path(
        sample((s) => curve(s, f)),
        orange,
        6,
      );
      for (const s of [0.2, 0.48, 0.74, 1]) {
        const pos = curve(s, 1);
        if (kind === 'markers') {
          dot(...curve(s, f), 7, blue);
          continue;
        }
        path([pos, curve(s, f)], ink, 3);
        dot(...pos, 7, gold);
      }
      break;
    }
    case 'loss':
      path(
        [
          [-60, -18],
          [60, -18],
        ],
        green,
        4,
        [7, 5],
      );
      path(
        sample((s) => [
          120 * s - 60,
          53 * Math.cos(11 * s) * Math.exp(-(1 + progress * 1.7) * s) - 18,
        ]),
        blue,
        5,
      );
      break;
    case 'lanes':
      for (const y of [-26, 0, 26]) {
        for (let i = 0; i < 5; i++)
          rect(-60 + i * 25, y - 8, 19, 16, i === Math.floor(t * 4) % 5 ? orange : blue, 2);
      }
      break;
    case 'reward': {
      const point = [-50 + 74 * progress, 27 - 48 * progress];
      for (const r of [34, 22, 10])
        path(
          sample((s) => [25 + r * Math.cos(2 * Math.PI * s), -8 + r * Math.sin(2 * Math.PI * s)]),
          green,
          3,
        );
      path([[-50, 27], point], blue, 4);
      dot(...point, 7, orange);
      break;
    }
    case 'network':
    case 'update':
      for (const side of [-1, 1])
        for (const y of [-21, 21]) {
          for (const v of [-32, 0, 32])
            path(
              [
                [side * 49, y],
                [0, v],
              ],
              '#96b2c3',
              3,
            );
          dot(side * 49, y, 7, blue);
        }
      for (const y of [-32, 0, 32]) dot(0, y, 8, kind === 'update' ? orange : blue);
      break;
    case 'shapes':
    case 'plan': {
      // Constant arc length with varying curvature. Show one selected
      // backbone from the same moving family of candidate shapes.
      const phase = 0.5 - 0.5 * Math.cos(3 * t);
      const selected = kind === 'plan';
      for (const j of [-2, -1, 0, 2, 1]) {
        const bend = (j * 0.92 + 0.34) * (0.32 + 0.68 * phase);
        const shape = sample((s) => [
          (72 * (1 - Math.cos(bend * s))) / bend,
          35 - (72 * Math.sin(bend * s)) / bend,
        ]);
        const highlight = selected && j === 1;
        const color = highlight ? orange : selected ? '#b1cbd9' : blue;
        path(shape, color, highlight ? 12 : 5);
        dot(...shape.at(-1), highlight ? 6 : 3, color);
      }
      rect(-18, 32, 36, 10, ink, 2);
      break;
    }
    case 'paths':
      for (const j of [-2, -1, 0, 1, 2]) {
        path(
          sample((s) => [-56 + 112 * s, 32 - 56 * s + 18 * j * Math.sin(s * Math.PI * 0.6)]),
          blue,
          3,
        );
      }
      dot(-56, 32, 7, ink);

      break;
    default:
      throw new Error('Unknown diagram symbol ' + kind);
  }
}
