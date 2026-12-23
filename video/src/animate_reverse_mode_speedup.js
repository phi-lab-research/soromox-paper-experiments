import { blue, gray, orange, line, sat } from './drawing.js';
import D from '../assets/curves.json';

export function autodiff(g, t) {
  const { text, roman, path, node, arrow, rect, note, layer, header, ellipse } = g;
  header('Computational Capabilities and Performance', 'Automatic differentiation of a simulation');
  const jac = t >= 17.5;
  const xs = jac ? [236, 705] : [236, 705, 1190, 1660];
  const labels = [jac ? 'State' : 'Inputs', 'Forward dynamics', 'Integration', 'Loss'];
  xs.forEach((x, i) => {
    node(labels[i], x, 340, 334, i === 1 && t >= 8, 34);
    g.math([jac ? 'state' : 'inputs', 'dynamics', 'trajectory', 'loss'][i], x, 226, 52);
    if (i < xs.length - 1)
      arrow(
        [
          [x + 167, 340],
          [xs[i + 1] - 171, 340],
        ],
        t - i,
        blue,
      );
    if (i > 0 && t > 3.6) {
      const back = t - 3.6 - (3 - i) * 1.04;
      arrow(
        [
          [x + 24, 398],
          [x + 24, 476],
          [xs[i - 1] - 24, 476],
          [xs[i - 1] - 24, 402],
        ],
        back / 1.02,
        orange,
        true,
      );
      if (t >= 10.7 && t < 14) {
        const replay = (t - 10.7 - (3 - i) * 0.91) / 0.9;
        if (replay >= 0 && replay <= 1)
          ellipse(x + 24 - (x - xs[i - 1] + 48) * replay, 476, 11, 11, orange);
      }
    }
  });
  layer(sat(t - 4.4), 0, 0, () =>
    text(
      t < 17.5
        ? 'Reverse mode propagates sensitivities from the loss to the inputs.'
        : 'Each reverse pass computes one row of the state Jacobian.',
      1080,
      549,
      34,
      '#b93816',
    ),
  );
  layer(sat((t - 8) / 0.5), 0, 0, () => {
    node('Analytical derivative', 705, 476, 330, true, 27, blue, 60);
    if (!jac) g.math('gradients', 240, 548, 38);
    roman('Analytical derivative of the dynamics', 705, 673, 48);
    g.math('analytical', 705, 770, 59);
    g.math('forces', 705, 877, 39);
  });
  layer(sat((t - 14) / 0.6), 0, 0, () => {
    path(
      [
        [1180, 620],
        [1180, 911],
      ],
      line,
      2,
    );

    // Expand the single reverse pass into successive Jacobian rows.
    if (jac)
      layer(sat((t - 17.5) / 0.45), 0, 0, () => {
        roman('State Jacobian', 1498, 233, 46);

        arrow(
          [
            [1354, 340],
            [880, 340],
          ],
          sat((t - 17.7) / 0.65),
          orange,
          true,
        );
        for (let row = 0; row < 6; row++) {
          const v = sat((t - 17.65 - row * 0.32) / 0.3);
          for (let j = 0; j < 12; j++)
            rect(1363 + j * 25, 302 + row * 13, 20, 9, j < 12 * v ? blue : line);
        }
      });
    layer(sat(Math.abs(t - 17.5) / 0.3), 0, 0, () => {
      text('Maximum speedup of analytical', 1510, 637, 33, gray);
      text('derivatives over JAX autodiff', 1510, 681, 33, gray);
      roman(jac ? 'Full state Jacobian' : 'Rollout loss gradient', 1510, 764, 44);
      const metric = jac ? 'state_jacrev' : 'rollout_gradient';
      const speed = (system) => D.reverse[system][metric].toFixed(jac ? 1 : 2);
      roman(`PCS   ${speed('pcs')}×     GVS   ${speed('gvs')}×`, 1510, 850, 43, blue);
    });
  });
  note(
    t < 3.6
      ? 'Forward simulation maps parameters, inputs, and the initial state to a scalar loss.'
      : t < 8
        ? 'The chain rule gives the loss gradient through every integration step.'
        : t < 14
          ? 'Analytical derivatives compose with automatic differentiation throughout the simulation.'
          : t < 17.5
            ? 'A reverse pass computes the gradient of the rollout loss.'
            : 'Repeated reverse passes give the full state Jacobian of the forward dynamics.',
  );
}
