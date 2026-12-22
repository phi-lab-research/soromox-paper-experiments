import { gold, blue, ink, gray, orange, green, line, sat } from './drawing.js';
import D from '../assets/curves.json';
import { cycle } from '../../paper_results/secVf_sampling_based_mpc/code/video_cycle.js';
import { learning } from './learning.js';

const wine = '#912b58',
  teal = '#007960',
  ochre = '#ae6a03';
const controllerColors = [green, gray, ochre, wine, blue, orange];
const phase = (u, arr) => arr.filter((cut) => u >= cut).length;
export function applications(g) {
  const { text, roman, flow, path, legend, node, arrow, chart, rect, note, layer, header } = g;
  // Animate the forward calculation, then the feedback or gradient path.
  function method(
    t,
    labels,
    feedback,
    equation,
    explain,
    description,
    reverse = false,
    feedbackIndex = 0,
  ) {
    const icons = {
      material: ['parameters', 'arm', 'markers', 'fit'],
      control: ['reference', 'feedback', 'arm', 'configuration'],
      gains: ['gains', 'feedback', 'arm', 'loss'],
      barrier: ['reference', 'constraint', 'forces', 'arm'],
    }[equation];
    flow(labels, t, {
      loop: feedback,
      y: 396,
      h: 202,
      size: 32,
      icons,
      period: 1.14,
      reverse,
      feedbackIndex,
    });
    layer(sat((t - 2.2) / 0.55), 0, 0, () => g.math(equation, 960, 730, 60));
    layer(sat((t - 3.75) / 0.5), 0, 0, () => text(explain, 960, 848, 36, gray));
    note(description);
  }
  function identification(t) {
    header(
      'Application Case Studies     /     Static-Equilibrium System Identification and Residual Learning',
      'Equilibrium shape of a tendon-driven arm',
    );
    if (t < 6)
      return method(
        t,
        ['Material parameters', 'GVS equilibrium', 'Predicted markers', 'Marker loss'],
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
        xt: [0, 25, 50, 75, 99],
        yt: [0, 3.5, 7],
        label: 'Optimization iteration',
        until: 99 * sat((v - 1) / 7.2),
        lines: [[D.identify.map((x) => x * 1000), blue]],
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
          xt: [0, 75, 150, 225, 299],
          yt: [0, 5, 10, 15, 20],
          label: 'Optimization iteration',
          until: 299 * sat((v - 1) / 8),
          lines: [[D.fit_trace, orange]],
        });
      } else {
        g.math('network', 1586, 623, 38);
        text('Pooled marker RMSE', 829, 623, 34, ink, '600', 'left');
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
        'Identifying the material parameters reduces pooled marker RMSE from 49.8 to 19.3 mm.',
        'For each input, SoRoMoX differentiates the marker loss with respect to the residual forces.',
        'The network learns to predict the fitted residual forces from tendon tensions.',
      ][k],
    );
  }
  function control(t) {
    if (t < 7) {
      header(
        'Application Case Studies     /     Model-based control',
        'Feedback control in configuration space',
      );
      return method(
        t,
        ['Reference', 'Controller', 'PCS dynamics', 'Configuration'],
        'Measured configuration and velocity',
        'control',
        'The controller can evaluate model terms at the current or desired state.',
        'The five controllers use the same robot, gains, and reference.',
        false,
        1,
      );
    }
    if (t < 22) {
      const u = t - 7;
      header(
        'Application Case Studies     /     Model-based control',
        u < 7.5 ? 'Setpoint regulation' : 'Trajectory tracking in configuration space',
      );
      ['PD', 'PID', 'Potential compensation', 'Feedforward', 'Computed torque'].forEach((v, i) =>
        text(v, 256 + 352 * i, 201, 29, controllerColors[i + 1], '600'),
      );
      g.math('curvature', 548, 675, 32);
      chart({
        x: 180,
        y: 720,
        w: 1586,
        h: 144,
        title: 'Bending curvature',
        xt: [0, 5, 10, 15, 20, 25, 30],
        yt: [-15, 0, 15],
        label: 'Time (s)',
        until: 2 * u,
        lines: [1, 2, 3, 4, 5, 0].map((i) => [
          D.ky.map((q) => q[i]),
          controllerColors[i],
          i ? [] : [10, 7],
          i ? 4 : 3,
        ]),
      });
      legend('Reference', 1470, 680, teal, [10, 7]);
      note(
        u < 7.5
          ? 'Potential compensation accounts for gravity and elasticity.'
          : 'Computed torque gives the smallest tracking error in every strain coordinate.',
      );
      return;
    }
    header(
      'Application Case Studies     /     Model-based control',
      'Operational-space impedance control',
    );
    const v = t - 22;
    flow(['Desired pose', 'Tip wrench', 'Generalized forces'], v, {
      x: 172,
      y: 206,
      width: 960,
      size: 28,
      h: 62,
      gap: 64,
    });
    [
      ['Position RMSE', '2.84 mm'],
      ['Orientation RMSE', '2.29°'],
    ].forEach(([a, b], j) => {
      layer(sat((v - 1 - j * 2) / 0.6), 0, 0, () => {
        text(a, 1552, 362 + 271 * j, 38, gray);
        roman(b, 1552, 465 + 271 * j, 82, blue);
      });
    });
    note('The tip Jacobian maps a desired wrench to generalized forces.');
  }
  function gains(t) {
    header(
      'Application Case Studies     /     Control gain optimization',
      'Differentiation through closed-loop dynamics',
    );
    if (t < 9)
      return method(
        t,
        ['Feedback gains', 'Controller', 'PCS simulation', 'Trajectory loss'],
        'Backpropagate through the closed loop',
        'gains',
        'The optimization variables are the diagonal entries of the three gain matrices.',
        'SoRoMoX differentiates the simulated response with respect to the controller gains.',
        true,
      );
    const u = t - 9,
      j = phase(u, [2.5, 5, 7.5, 10]),
      step = D.gain.steps[j];
    roman('Initial gains', 333, 232, 43);
    roman('Iteration ' + step, 872, 232, 43, blue);
    g.math('logloss', 1560, 328, 38);
    const losses = D.gain.loss.map((x) => Math.log10(x));
    chart({
      x: 1260,
      y: 374,
      w: 530,
      h: 333,
      title: 'Trajectory loss',
      xt: [0, 20, 40, 60, 80, 99],
      yt: [-4, -3, -2, -1],
      label: 'Optimization iteration',
      lines: [[losses, orange]],
      until: step,
      cursor: true,
    });
    g.math('gain' + step, 1524, 868, 51);
    note(
      j === 4
        ? 'The optimized controller settles in 455 ms.'
        : 'The same reference and initial state are used at each optimization step.',
    );
  }
  function contact(t) {
    header(
      'Application Case Studies     /     Safety-constrained control',
      'Contact force regulation with a barrier function',
    );
    if (t < 10)
      return method(
        t,
        ['Goal tracking', 'Force constraint', 'Tendon forces', 'PCS dynamics'],
        'State and contact force',
        'barrier',
        'The minimum clearance determines the contact force bound.',
        'SoRoMoX provides the kinematic and dynamic derivatives of the contact constraint.',
      );
    const u = t - 10;
    roman('Nominal', 324, 216, 44, blue);
    roman('Force constrained', 841, 216, 44, '#c43b16');
    ['force', 'distance'].forEach((key, i) => {
      const lines = [
        [D.contact.without[key], blue],
        [D.contact.with[key], orange],
      ];
      if (i === 0) {
        lines.unshift([[5, 5], gray, [8, 7], 3]);
        legend('Limit', 1590, 224, gray, [8, 7]);
      }
      chart({
        x: 1238,
        y: 270 + 370 * i,
        w: 548,
        h: 182,
        title: ['Peak contact force (N)', 'Distance to target (mm)'][i],
        xt: [0, 2, 4, 6, 8],
        yt: i ? [0, 60, 120] : [0, 5, 20, 35],
        label: 'Time (s)',
        until: 8 * sat(u / 10),
        lines,
      });
    });
    note(
      u < 5
        ? 'The contact force limit is 5 N.'
        : 'Peak force falls from 33.61 to 4.99 N. The final goal error increases to 30.06 mm.',
    );
  }
  function planning(t) {
    if (t >= 18) {
      header(
        'Application Case Studies     /     Sampling-Based Model Predictive Control',
        'Nonprehensile manipulation along a square path',
      );
      roman('Box', 508, 199, 40);
      roman('Cylinder', 1412, 199, 40);
      note('The same controller guides both objects through four successive target positions.');
      return;
    }
    header(
      'Application Case Studies     /     Sampling-Based Model Predictive Control',
      'Receding-horizon planning with a soft tentacle',
    );
    let u = Math.max(0, t - 2),
      k = 0;
    while (u > cycle(k)) u -= cycle(k++);
    const f = u / cycle(k);
    const j = phase(f, [0.23, 0.55, 0.72]);
    const actions = [
      'Sample tendon forces and base velocities',
      'Simulate candidate trajectories on the GPU',
      'Select the lowest-cost sequence',
      'Apply the first action',
    ];
    actions.forEach((s, i) => {
      const y = 281 + 151 * i;
      node('', 1465, y, 726, k < 3 && i === j, 30, i === 2 ? '#c43b16' : blue, 88);
      g.icon(['forces', 'paths', 'plan', 'arm'][i], 1168, y, t, 0.69);
      text(s, 1231, y, 28, ink, '500', 'left');
      if (i < 3)
        arrow(
          [
            [1465, y + 44],
            [1465, y + 104],
          ],
          k >= 3 || j > i ? 1 : 0,
        );
    });
    legend('Sampled plans', 1150, 879, blue);
    legend('Selected plan', 1516, 879, orange);
    note(
      t < 7
        ? 'SoRoMoX evaluates candidate motions in parallel over a common prediction horizon.'
        : 'After each action, the planner samples new trajectories from the updated state.',
    );
  }
  return { identification, control, gains, contact, planning, learning: learning(g) };
}
