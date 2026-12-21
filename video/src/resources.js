import QRCode from 'qrcode';
import { urls } from './timeline.js';
import { ink, blue, paper } from './drawing.js';
export function endCard(g) {
  const codes = urls.map((url) => QRCode.create(url, { errorCorrectionLevel: 'H' }).modules);
  const { rect, text, logo, path, roman } = g;
  return () => {
    logo('soromox', 960, 161, 412, 258);
    text('pip install soromox', 960, 372, 55, blue, 'mono');
    codes.forEach(({ size, data }, i) => {
      const x = 402 + 558 * i,
        y = 680,
        s = Math.floor(390 / size);
      data.forEach((v, j) => {
        if (v)
          rect(x + ((j % size) - size / 2) * s, y + (Math.floor(j / size) - size / 2) * s, s, s, ink);
      });
      rect(x - 35, y - 35, 70, 70, paper, 8);
      if (i === 0) {
        for (const a of [-1, 1])
          path(
            [
              [x, y - 14],
              [x + a * 10, y - 19],
              [x + a * 26, y - 19],
              [x + a * 26, y + 17],
              [x + a * 10, y + 17],
              [x, y + 22],
              [x, y - 14],
            ],
            blue,
            4,
          );
      } else if (i === 1) {
        for (const a of [-1, 1])
          path(
            [
              [x + a * 14, y - 14],
              [x + a * 27, y],
              [x + a * 14, y + 14],
            ],
            blue,
            5,
          );
        path(
          [
            [x - 6, y + 20],
            [x + 6, y - 20],
          ],
          blue,
          4,
        );
      } else {
        path(
          [
            [x - 22, y - 22],
            [x - 22, y + 20],
            [x + 25, y + 20],
          ],
          blue,
          4,
        );
        path(
          [
            [x - 15, y + 8],
            [x - 2, y - 6],
            [x + 8, y],
            [x + 24, y - 19],
          ],
          blue,
          5,
        );
      }
      roman(['Documentation', 'Source code', 'Experiments'][i], x, 948, 49);
    });
  };
}
