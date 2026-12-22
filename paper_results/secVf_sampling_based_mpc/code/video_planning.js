import { sample, clamp, red, blue, gold, green } from '../../rendering/video/studio.js';
export function setup(S, d, id) {
  const teaser = id === 'shapePlans',
    planning = teaser || id === 'receding',
    obj = planning ? 'box' : id,
    states = d[obj],
    goals = d[obj + 'Goal'],
    poses = d[obj + 'Pose'];
  S.look([0.485, -0.834, 0.704], [0.1, -0.05, 0.195]);
  function prop(p) {
    let mesh =
      obj === 'box'
        ? S.add(new S.T.BoxGeometry(0.05, 0.05, 0.05), gold, p.slice(0, 3))
        : S.disk(p.slice(0, 3), 0.025, 0.05, gold);
    if (obj === 'box') mesh.quaternion.fromArray(p, 3);
    else mesh.quaternion.premultiply(new S.T.Quaternion().fromArray(p, 3));
  }
  // Sample the base, the deforming backbone and the pushed cube at the
  // same horizon time. Only the executed state casts a shadow.
  function prediction(arm, cube, selected, fade) {
    const [x, y, yaw] = cube;
    const color = selected ? red : blue;
    const alpha = (selected ? 0.72 : 0.12) * fade;
    S.rod(arm, 0.014, color, alpha, 0.0048);
    const [bx, by, bz] = arm[0];
    for (const [r, h, z] of [
      [0.031, 0.01, 0.005],
      [0.036, 0.005, 0.012],
    ]) {
      const m = S.add(new S.T.CylinderGeometry(r, r, h, 36), color, [bx, by, bz + z], alpha);
      m.rotation.x = Math.PI / 2;
      m.renderOrder = selected ? 3 : 1;
    }
    const mesh = S.add(new S.T.BoxGeometry(0.05, 0.05, 0.05), color, [x, y, 0.025], alpha * 0.64);
    mesh.rotation.z = yaw;
    mesh.renderOrder = selected ? 3 : 1;
    // A thin outline preserves the yaw when several predictions coincide.
    const edges = new S.T.EdgesGeometry(mesh.geometry);
    const wire = new S.T.LineSegments(
      edges,
      new S.T.LineBasicMaterial({
        color,
        transparent: true,
        opacity: fade * (selected ? 0.98 : 0.19),
        depthWrite: false,
      }),
    );
    wire.renderOrder = selected ? 4 : 2;
    mesh.add(wire);
    mesh.geometry.addEventListener('dispose', () => {
      edges.dispose();
      wire.material.dispose();
    });
  }
  return (t) => {
    // Show a complete plan first, then shorten each successive planning cycle.
    let k = 0,
      u = 0,
      f;
    if (planning) {
      // The introduction follows two contact-rich cycles at a readable pace.
      let left = t;
      if (teaser) {
        k = 3 + Math.min(1, Math.floor(t / 5));
        left = ((t % 5) / 5) * cycle(k);
      }
      while (k < states.length - 2 && left > cycle(k)) {
        left -= cycle(k);
        k++;
      }
      u = clamp(left / cycle(k));
      f = k + clamp((u - 0.72) / 0.28);
    } else f = clamp(t / 14.85) * (states.length - 1);
    const arm = sample(states, f),
      g = goals[Math.min(Math.floor(f), goals.length - 1)];
    S.floor();
    const corners = [
      [0.05, 0, 0.001],
      [0.05, -0.1, 0.001],
      [0.15, -0.1, 0.001],
      [0.15, 0, 0.001],
    ];
    corners.forEach((p, i) => S.rod([p, corners[(i + 1) % 4]], 0.0016, green));
    S.disk([...g, 0.0015], 0.022, 0.002, green);
    prop(sample(poses, f));
    if (planning) {
      const forecast = d.forecasts[k],
        cubes = d.cubeForecasts[k];
      const h = clamp(u / 0.55) * (forecast[0].length - 1);
      const fade = clamp(u / 0.09) * (1 - clamp((u - 0.72) / 0.25));
      for (let i = forecast.length - 1; i >= 0 && fade > 0; i--) {
        const points = sample(forecast[i], h);
        const cube = sample(cubes[i], h);
        const selected = i === 0;
        prediction(points, cube, selected, fade);
        if (selected && h > 0.1) {
          const trail = forecast[i].slice(0, Math.ceil(h)).map((x) => x[0]);
          trail.push(points[0]);
          if (new S.T.Vector3(...trail[0]).distanceTo(new S.T.Vector3(...points[0])) > 0.002)
            S.rod(trail, 0.0017, red, 0.89 * fade);
        }
      }
    }
    S.rod(arm, 0.015, red, 1, 0.0048);
    S.base(arm[0], 0.022, [0, 0, -1]);
  };
}
import { cycle } from './video_cycle.js';
