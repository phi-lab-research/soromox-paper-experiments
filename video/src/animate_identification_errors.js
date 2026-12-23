import { gold, blue, ink, orange, sat, phase } from './drawing.js';
import D from '../assets/curves.json';
import {
  iteration,
  parameterEnd,
  residualEnd,
} from '../../paper_results/secVa_system_identification/code/identification_iteration_timing.js';
const wine = '#912b58',
  teal = '#007960';

export function identification(g, t, method) {
  const { text, roman, flow, node, arrow, chart, rect, note, header } = g;
  header(
    'Application Case Studies     /     Static-Equilibrium System Identification and Residual Learning',
    'Equilibrium shape of a tendon-driven arm',
  );
  if (t < 6)
    return method(
      t,
      ['Material parameters', 'Static equilibrium', 'Predicted markers', 'Marker loss'],
      'Loss gradient with respect to the material parameters',
      'material',
      'Young’s modulus, Poisson’s ratio, and mass density',
      'SoRoMoX differentiates the equilibrium prediction with respect to material properties.',
      true,
    );
  const u = t - 6,
    k = phase(u, [9, 19]),
    v = u - [0, 9, 19][k];
  const stages = ['Initial model', 'Identified model', 'Fitted residuals', 'Learned residual'];
  roman(
    ['Parameter identification', 'Residual force estimation', 'Residual force prediction'][k],
    1309,
    242,
    48,
  );
  const labels = [
    ['Material|parameters', 'Equilibrium|model', 'Marker|loss'],
    ['Residual|forces', 'Identified|model', 'Marker|loss'],
    ['Tendon|forces', 'Neural|network', 'Residual|forces'],
  ][k];
  flow(labels, v, {
    x: 826,
    y: 389,
    width: 985,
    gap: 85,
    h: 113,
    period: 1.35,
    reverse: true,
    loop: ['Update parameters by gradient descent', 'Update residual forces with Adam', ''][k],
  });
  if (k === 2 && v < 3.15) {
    text('Fitted forces', 985, 540, 33, ink);
    arrow(
      [
        [1110, 540],
        [1318, 540],
        [1318, 450],
      ],
      v / 1.45,
      orange,
    );
    text('Training targets', 1530, 540, 33, '#be3914');
  } else if (k === 2) {
    arrow(
      [
        [1675, 447],
        [1675, 534],
        [1503, 534],
      ],
      (v - 3.15) / 0.8,
    );
    node('Identified model', 1310, 534, 384, v > 3.4);
    arrow(
      [
        [1117, 534],
        [1064, 534],
      ],
      (v - 3.5) / 0.8,
    );
    text('Shape', 984, 534, 34, blue);
  }
  g.ellipse(119, 892, 10, 10, gold);
  text('Measured', 147, 892, 31, ink, '500', 'left');
  text(
    ['Parameter fit', 'Residual fit', 'Learned residual'][k],
    534,
    892,
    31,
    [blue, '#b93816', wine][k],
  );
  if (k === 0) {
    g.math('scale', 1256, 638, 33);
    chart({
      x: 920,
      y: 684,
      w: 830,
      h: 162,
      title: 'Identification loss',
      xt: [0, 10, 20, 30, 40, 50, 60, parameterEnd],
      yt: [0, 3.5, 7],
      label: 'Optimization iteration',
      until: iteration(0, v),
      lines: [[D.identify.slice(0, parameterEnd + 1).map((x) => x * 1000), blue]],
    });
  } else {
    if (k === 1) {
      g.math('residual', 1630, 640, 43);
      chart({
        x: 920,
        y: 684,
        w: 830,
        h: 162,
        title: 'Marker RMSE for one input (mm)',
        xt: [0, 20, 40, 60, 80, residualEnd],
        yt: [0, 5, 10, 15, 20],
        label: 'Optimization iteration',
        until: iteration(1, v),
        lines: [[D.fit_trace.slice(0, residualEnd + 1), orange]],
      });
    } else {
      g.math('network', 1586, 623, 38);
      text('Final pooled marker RMSE', 829, 623, 34, ink, '600', 'left');
      [D.rmse[0], D.rmse[1], D.fitted, D.rmse[2]].forEach((err, j) => {
        let y = 693 + 67 * j;
        text(stages[j], 829, y, 32, ink, '500', 'left');
        rect(1144, y - 13, 478, 26, '#e6edf1');
        rect(
          1144,
          y - 13,
          ((478 * err) / 50) * sat((v - 0.4 * j) / 0.8),
          26,
          [blue, orange, teal, wine][j],
        );
        text(err.toFixed(1) + ' mm', 1814, y, 35, ink, '500', 'right');
      });
    }
  }
  note(
    [
      'Marker errors guide the updates to Young’s modulus, Poisson’s ratio and density.',
      'For each input, SoRoMoX differentiates the marker loss with respect to the residual forces.',
      'The network learns to predict the fitted residual forces from tendon tensions.',
    ][k],
  );
}
