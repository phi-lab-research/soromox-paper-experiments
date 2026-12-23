import { sample, clamp, red } from '../../rendering/video/studio.js';
export const windowAt = (t) => (t < 10 ? [Math.floor(t / 2.5), t % 2.5] : [4, clamp(t - 10, 5)]);
export function setup(S, d) {
  S.look([0.338, -0.14, -0.103], [0, 0, -0.052]);
  return (t) => {
    let [step, u] = windowAt(t);
    for (let l = 0; l < 2; l++) {
      // Align the two simulations at equal physical times and reset together.
      const shift = ([x, y, z]) => [x + 0.031 * (l ? 1 : -1), -y + 0.076 * (l ? 1 : -1), -z];
      let pts = sample(d.body[l ? step : 0], u * 50).map(shift);
      S.base(pts[0], 0.02, [0, 0, -1]);
      S.rod(pts, 0.02, red);
      S.mark(shift(d.target), 0.005);
      S.mark(pts.at(-1), 0.0026, 0xffffff);
    }
  };
}
