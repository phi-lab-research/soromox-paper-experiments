import { sample, red, green, blue } from '../../rendering/video/studio.js';
// Orthographic view so identical target trajectories have identical projections.
export function setup(S, d) {
  const h = 0.392,
    w = (h * 1280) / 500;
  S.cam.projectionMatrix.makeOrthographic(-w / 2, w / 2, h / 2, -h / 2, 0.01, 4);
  S.look([0, -0.87, 0.6], [0, 0, 0.122]);
  return (t) => {
    const k = Math.floor(t / 4),
      f = ((t % 4) / 4) * (d.body[k][0].length - 1);
    S.floor(-0.016);
    for (let i = 0; i < 2; i++) {
      const shift = ([x, y, z]) => [x + (w / 4) * (i ? 1 : -1), y, z];
      const arm = sample(d.body[k][i], f).map(shift);
      const goal = shift(sample(d.ball[k][i], f));
      S.base(arm[0], 0.025);
      S.rod(arm, 0.025, i ? red : blue);
      S.ball(goal, 0.012, green);
      S.mark(goal, 0.0145, green);
      S.mark(arm.at(-1), 0.005, 0xffffff);
    }
  };
}
