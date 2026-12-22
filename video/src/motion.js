import { green, ink, orange, paper } from './drawing.js';

// Side view of a sampled backbone. Compute errors before projection.
export function armView(g, body, target, x, y, scale, hanging = false) {
  const project = ([a, b, z]) => [
    x + scale * (hanging ? -0.241 * a - 0.97 * b : 0.94 * a - 0.342 * b),
    y + scale * (hanging ? z : -z),
  ];
  const curve = body.map(project);
  const tip = curve.at(-1);
  const goal = project(target);
  const error = Math.hypot(...body.at(-1).map((v, i) => v - target[i]));
  g.path(curve, '#c23f20', 24);
  g.path(curve, orange, 21);
  g.ellipse(...tip, 12, 12, orange);
  g.rect(x - 32, y - 9, 64, 18, ink, 5);
  g.rect(x - 24, y + (hanging ? 8 : -14), 48, 6, '#415363', 3);
  g.path([tip, goal], ink, 3, [5, 4]);
  g.ellipse(...tip, 4, 4, ink);
  g.ellipse(...goal, 10, 10, paper);
  g.ellipse(...goal, 8, 8, green);
  return error;
}
