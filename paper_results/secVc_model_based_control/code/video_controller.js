import { sample, red, green } from '../../rendering/video/studio.js';
export function setup(S, d) {
  // Orthographic projection keeps all five controllers at the same scale.
  let w = 0.87,
    h = 0.2088;
  S.cam.projectionMatrix.makeOrthographic(-w / 2, w / 2, h / 2, -h / 2, 0.01, 5);
  S.look([0.05, -0.8, 0.12], [0.05, 0, 0]);
  return (t) => {
    let k = (t / 15) * (d.body.length - 1);
    let ref = sample(d.reference, k);
    let q = sample(d.body, k);
    for (let j = 0; j < 5; j++) {
      const shift = ([x, y, z]) => [x + ((j - 2) * w) / 5, y, z];
      let p = q[j].map(shift),
        target = ref.map(shift);
      S.base(p[0], 0.02, [1, 0, 0]);
      S.rod(p, 0.02, red);
      S.rod(target, 0.002, green, 0.65);
      S.mark(target.at(-1), 0.006);
      S.mark(p.at(-1), 0.003, 0xffffff);
    }
  };
}
