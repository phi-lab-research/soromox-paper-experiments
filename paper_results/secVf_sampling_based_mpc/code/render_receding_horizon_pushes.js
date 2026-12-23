import {
  cycle,
  previewOpacity,
  objectVisibility,
  firstPushStep,
  openingStep,
} from './replanning_timing.js';
import { franka } from './draw_franka_predictions.js';
import { sample, clamp, mix, red, blue, gold, green } from '../../rendering/video/studio.js';
export function setup(S, d, id) {
  const teaser = id === 'shapePlans',
    planning = id === 'receding',
    obj = planning || teaser ? 'box' : id,
    states = d[obj],
    goals = d[obj + 'Goal'],
    poses = d[obj + 'Pose'];
  const moveArm = franka(S, d.franka, obj, planning);
  S.cam.fov = 34.5;
  S.cam.updateProjectionMatrix();
  S.renderer.shadowMap.type = S.T.PCFShadowMap;
  S.light.shadow.radius = 5;
  const closeEye = [0.49, -0.667, 0.548],
    closeTarget = [0.074, -0.049, 0.193];
  if (planning || teaser) S.look([0.51, -0.69, 0.575], [0.073, -0.049, 0.204]);
  // The gold object owns its silhouette, even where the projected prediction
  // has the same depth. Apply the mask to both faces and edge strokes.
  const outsideSolid = {
    stencilWrite: true,
    stencilFunc: S.T.EqualStencilFunc,
    stencilRef: 0,
  };
  let currentObject, pixelSize;
  function prop(p) {
    const mesh =
      obj === 'box'
        ? S.add(new S.T.BoxGeometry(0.05, 0.05, 0.05), gold, p.slice(0, 3))
        : S.disk(p.slice(0, 3), 0.025, 0.05, gold);
    if (obj === 'box') mesh.quaternion.fromArray(p, 3);
    else mesh.quaternion.premultiply(new S.T.Quaternion().fromArray(p, 3));
    Object.assign(mesh.material, {
      stencilWrite: true,
      stencilRef: 1,
      stencilZPass: S.T.ReplaceStencilOp,
    });
    currentObject = [p[0], p[1], new S.T.Euler().setFromQuaternion(mesh.quaternion, 'ZYX').z];
    pixelSize =
      (2 *
        S.cam.position.distanceTo(mesh.position) *
        Math.tan(S.T.MathUtils.degToRad(S.cam.fov / 2))) /
      S.renderer.domElement.height;
  }
  // Sample the base, the deforming backbone and the pushed object at the
  // same horizon time. Only the executed state casts a shadow.
  function prediction(arm, [x, y, yaw], selected, fade) {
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
    const visibility = objectVisibility(obj, currentObject, [x, y, yaw], pixelSize);
    if (visibility === 0) return;
    const shape =
      obj === 'box'
        ? new S.T.BoxGeometry(0.05, 0.05, 0.05)
        : new S.T.CylinderGeometry(0.025, 0.025, 0.05, 48).rotateX(Math.PI / 2);
    const mesh = S.add(shape, color, [x, y, 0.025], alpha * 0.64 * visibility);
    Object.assign(mesh.material, outsideSolid);
    mesh.rotation.z = yaw;
    mesh.renderOrder = selected ? 3 : 1;
    // A thin outline preserves the yaw when several predictions coincide.
    const edges = new S.T.EdgesGeometry(mesh.geometry, 12);
    const wire = new S.T.LineSegments(
      edges,
      new S.T.LineBasicMaterial({
        color,
        transparent: true,
        opacity: fade * visibility * (selected ? 0.98 : 0.19),
        ...outsideSolid,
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
  function trail(points, fade) {
    const path = [points[0]];
    for (const p of points.slice(1)) {
      if (new S.T.Vector3(...p).distanceTo(new S.T.Vector3(...path.at(-1))) > 0.001) path.push(p);
    }
    if (path.length > 1) S.rod(path, 0.0018, red, 0.52 * fade);
  }
  return (t) => {
    // Show a complete plan first, then shorten each successive planning cycle.
    let k = 0,
      u = 0,
      f;
    if (planning) {
      let left = t;
      while (k + firstPushStep < states.length - 2 && left > cycle(k)) {
        left -= cycle(k);
        k++;
      }
      u = clamp(left / cycle(k));
      k += firstPushStep;
      f = k + clamp((u - 0.72) / 0.28);
    } else if (teaser) {
      f = openingStep(t);
    } else {
      f = clamp(t / 14.85) * (states.length - 1);
      // Both views use the same camera clock, independent of replan count.
      const progress = clamp((t - 1.45) / 3.8);
      const zoom = progress ** 3 * (10 - 15 * progress + 6 * progress ** 2);
      S.look(mix([0.98, -0.92, 0.84], closeEye, zoom), mix([0.22, 0.16, 0.32], closeTarget, zoom));
    }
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
    const pose = sample(poses, f);
    prop(pose);
    if (planning) {
      const forecast = d.forecasts[k],
        cubes = d.cubeForecasts[k];
      const h = clamp(u / 0.55) * (forecast[0].length - 1);
      const fade = clamp(u / 0.09) * (1 - clamp((u - 0.72) / 0.25));
      // Distinguish the selected rollout while the predictions advance.
      // Clear the other samples as the diagram reaches the selection step.
      const alternatives = 1 - clamp((u - 0.55) / 0.1);
      moveArm(f, h, fade);
      for (let i = forecast.length - 1; i >= 0 && fade > 0; i--) {
        if (i > 0 && alternatives === 0) continue;
        const points = sample(forecast[i], h);
        const cube = sample(cubes[i], h);
        const selected = i === 0;
        prediction(points, cube, selected, fade * (selected ? 1 : alternatives));
        if (selected && h > 0.1) {
          const trail = forecast[i].slice(0, Math.ceil(h)).map((x) => x[0]);
          trail.push(points[0]);
          if (new S.T.Vector3(...trail[0]).distanceTo(new S.T.Vector3(...points[0])) > 0.002)
            S.rod(trail, 0.0017, red, 0.89 * fade);
        }
      }
    } else {
      moveArm(f);
      // Hold the first three predictions of the selected rollout until the
      // next replan. Index zero is the measured state, not a prediction.
      const step = Math.floor(f);
      if (step < states.length - 1) {
        const plan = d[obj + 'Plan'][step].slice(1, 1 + previewOpacity.length),
          object = d[obj + 'PlanPose'][step].slice(1, 1 + previewOpacity.length);
        const fade = clamp(states.length - 1 - f);
        for (let i = plan.length - 1; i >= 0; i--)
          prediction(plan[i], object[i], true, previewOpacity[i] * fade);
        for (const index of [0, -1]) trail([arm.at(index), ...plan.map((x) => x.at(index))], fade);
        trail(
          [pose, ...object].map(([x, y]) => [x, y, 0.003]),
          fade,
        );
      }
    }
    S.rod(arm, 0.015, red, 1, 0.0048);
    S.base(arm[0], 0.022, [0, 0, -1]);
  };
}
