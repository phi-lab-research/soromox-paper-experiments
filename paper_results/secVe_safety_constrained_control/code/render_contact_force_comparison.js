import { sample, clamp, blue, red, orchid } from '../../rendering/video/studio.js';
export function setup(S, d) {
  S.look([0.05, -1.04, -0.16], [0.05, 0, -0.18]);
  return (t) => {
    for (let l = 0; l < 2; l++) {
      const shift = ([x, y, z]) => [
        0.90631 * x + 0.42262 * y + 0.226 * (l ? 1 : -1),
        0.42262 * x - 0.90631 * y,
        -z,
      ];
      const pts = sample(d[l ? 'with' : 'without'].body, clamp(t / 10) * 240).map(shift);
      S.base(pts[0], 0.036, [0, 0, -1]);
      const color = l ? red : blue;
      S.rod(pts, 0.036, color);
      S.ball(pts.at(-1), 0.036, color);
      d.obstacles.forEach((v, i) => S.ball(shift(v), d.radius[i], orchid));
      S.mark(shift(d.target), 0.013);
      S.mark(pts.at(-1), 0.007, 0xffffff);
    }
  };
}
