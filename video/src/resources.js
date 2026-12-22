import QRCode from 'qrcode';
import { urls } from './timeline.js';
import { ink, blue, paper, line, sat } from './drawing.js';

export function endCard(g) {
  const codes = urls.map(
    (url) => QRCode.create(url, { errorCorrectionLevel: 'H', version: 5 }).modules,
  );
  const { rect, text, logo, path, roman, layer, ellipse } = g;
  const colors = ['#c44823', blue, '#08795f'];
  function emblem(i) {
    ellipse(0, 0, 62, 62, paper);
    ellipse(0, 0, 53, 53, colors[i]);
    // Symbols remain inside the error-corrected centre of each code.
    const stroke = (points, w = 5) => path(points, paper, w);
    if (i === 1) {
      for (const a of [-1, 1]) {
        stroke([
          [0, -19],
          [14 * a, -25],
          [33 * a, -25],
          [33 * a, 19],
          [14 * a, 19],
          [0, 25],
          [0, -19],
        ]);
        stroke(
          [
            [9 * a, -8],
            [16 * a, -11],
            [25 * a, -11],
          ],
          3,
        );
        stroke(
          [
            [9 * a, 3],
            [16 * a, 0],
            [25 * a, 0],
          ],
          3,
        );
      }
    } else if (i === 2) {
      for (const a of [-1, 1])
        stroke(
          [
            [a * 18, -18],
            [a * 36, 0],
            [a * 18, 18],
          ],
          7,
        );
      stroke(
        [
          [-8, 28],
          [8, -28],
        ],
        6,
      );
    } else {
      stroke([
        [-21, -29],
        [7, -29],
        [22, -14],
        [22, 29],
        [-21, 29],
        [-21, -29],
      ]);
      stroke(
        [
          [7, -29],
          [7, -14],
          [22, -14],
        ],
        4,
      );
      for (const y of [-4, 6, 16])
        stroke(
          [
            [-11, y],
            [y === 16 ? 4 : 12, y],
          ],
          4,
        );
    }
  }
  return (t) => {
    logo('soromox', 960, 150, 456, 262);
    const reveal = sat(t / 0.6);
    for (const a of [-1, 1])
      path(
        [
          [960 + a * 410, 345],
          [960 + a * (410 + 377 * reveal), 345],
        ],
        line,
        2,
      );
    text('pip install soromox', 960, 346, 57, blue, 'mono');
    codes.forEach(({ size, data }, i) => {
      const x = 402 + 558 * i,
        y = 678,
        s = 12;
      layer(sat((t - 0.18 - 0.11 * i) / 0.42), x, y, () => {
        data.forEach((v, j) => {
          if (v)
            rect(
              Math.round(((j % size) - size / 2) * s),
              Math.round((Math.floor(j / size) - size / 2) * s),
              s,
              s,
              ink,
            );
        });
        emblem(i);
        roman(['Paper', 'Documentation', 'GitHub'][i], 0, 289, 50, ink);
      });
    });
  };
}
