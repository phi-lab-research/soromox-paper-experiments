import { sample, red, blue } from '../../rendering/video/studio.js';
export function setup(S, d) {
  const names = ['planar_pcs', 'spatial_pcs', 'complex_gvs', 'tendon_driven_gvs'];
  return (t) => {
    const j = Math.floor(t / 3),
      view = j === 0 ? [0, -1.65] : j === 3 ? [-1.15, -1.15] : [1.15, -1.15];
    const mid = [-0.17, j === 0 ? 0 : j === 3 ? 0.17 : -0.17, 0.26];
    S.look([view[0] + mid[0], view[1] + mid[1], 0.52], mid);
    const [a, b] = d[names[j]].map((x) => sample(x, (t % 3) * 40));
    S.base(a[0], 0.048);
    S.rod(b, 0.036, red, 0.28);
    S.rod(b, 0.005, red);
    // A dashed overlay keeps coincident centerlines visible.
    for (let k = 0; k < a.length - 1; k += 2) S.rod(a.slice(k, k + 2), 0.0065, blue);
  };
}
