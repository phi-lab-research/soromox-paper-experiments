import { previewOpacity } from './video_cycle.js';

// Each translucent arm shares the solid arm's geometry.
export function franka({ T, scene }, { meshes, ...poses }, trial) {
  const makeLinks = () => {
    const groups = Array.from({ length: 8 }, () => new T.Group());
    scene.add(...groups);
    return groups;
  };
  const links = makeLinks();
  const { executed, predicted } = poses[trial];
  if (predicted.some((row) => row.length !== previewOpacity.length))
    throw new Error('Regenerate the three Franka predictions with video_franka.py');
  const ghosts = previewOpacity.map((opacity) => ({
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
  return (f) => {
    const k = Math.floor(f),
      a = executed[k],
      b = executed[Math.ceil(f)];
    links.forEach((link, i) => {
      link.position.fromArray(a[i]).lerp(p.fromArray(b[i]), f - k);
      link.quaternion.fromArray(a[i], 3).slerp(q.fromArray(b[i], 3), f - k);
    });
    ghosts.forEach(({ links, material, opacity }, index) => {
      const pose = predicted[k]?.[index];
      material.opacity = opacity * Math.min(1, predicted.length - f);
      links.forEach((link, i) => {
        link.visible = !!pose;
        if (!pose) return;
        link.position.fromArray(pose[i]);
        link.quaternion.fromArray(pose[i], 3);
      });
    });
  };
}
