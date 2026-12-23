import { previewOpacity } from './replanning_timing.js';

// Each translucent arm shares the solid arm's geometry.
export function franka({ T, scene }, { meshes, ...poses }, trial, sweep = false) {
  const makeLinks = () => {
    const groups = Array.from({ length: 8 }, () => new T.Group());
    scene.add(...groups);
    return groups;
  };
  const links = makeLinks();
  const { executed, predicted } = poses[trial];
  if (predicted.some((row) => row.length !== 10))
    throw new Error('Regenerate the full Franka horizon with export_franka_meshes_and_poses.py');
  const ghosts = (sweep ? [1] : previewOpacity).map((opacity) => ({
    links: makeLinks(),
    opacity: 0.64 * opacity,
    material: new T.MeshStandardMaterial({
      color: 0xf27f61,
      roughness: 0.62,
      transparent: true,
      depthWrite: false,
      // Draw predictions only outside the silhouette of the solid arm.
      stencilWrite: true,
      stencilFunc: T.EqualStencilFunc,
      stencilRef: 0,
    }),
  }));
  const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
  for (const { link, vertices, normals, faces, color } of meshes) {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.BufferAttribute(new Float32Array(decode(vertices)), 3));
    geometry.setAttribute('normal', new T.BufferAttribute(new Float32Array(decode(normals)), 3));
    geometry.setIndex(new T.BufferAttribute(new Uint32Array(decode(faces)), 1));
    const paint = new T.Color().setRGB(
      ...color.map((v) => Math.max(46, Math.min(226, v)) / 255),
      T.SRGBColorSpace,
    );
    const mesh = new T.Mesh(
      geometry,
      new T.MeshStandardMaterial({
        color: paint,
        roughness: 0.52,
        stencilWrite: true,
        stencilRef: 1,
        stencilZPass: T.ReplaceStencilOp,
      }),
    );
    mesh.castShadow = true;
    links[link].add(mesh);
    // The pedestal never moves.
    if (link > 0)
      for (const ghost of ghosts) {
        const part = new T.Mesh(geometry, ghost.material);
        part.renderOrder = -1;
        ghost.links[link].add(part);
      }
  }
  const p = new T.Vector3(),
    q = new T.Quaternion();
  function place(groups, a, b, u) {
    groups.forEach((link, i) => {
      link.position.fromArray(a[i]).lerp(p.fromArray(b[i]), u);
      link.quaternion.fromArray(a[i], 3).slerp(q.fromArray(b[i], 3), u);
    });
  }
  return (f, horizon, fade) => {
    const k = Math.floor(f);
    place(links, executed[k], executed[Math.ceil(f)], f - k);
    ghosts.forEach(({ links, material, opacity }, index) => {
      const visible = k < predicted.length && (!sweep || fade > 0);
      for (const link of links) link.visible = visible;
      if (!visible) return;
      if (sweep) {
        // Interpolate the wrist at the same prediction time as the selected backbone.
        const at = (i) => (i === 0 ? executed[k] : predicted[k][i - 1]);
        const j = Math.floor(horizon);
        place(links, at(j), at(Math.ceil(horizon)), horizon - j);
        material.opacity = opacity * fade;
      } else {
        const pose = predicted[k][index];
        place(links, pose, pose, 0);
        material.opacity = opacity * Math.min(1, predicted.length - f);
      }
    });
  };
}
