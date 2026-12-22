import { evaluationSeconds } from './timeline.js';
import { evaluation } from './evaluation.js';
import { overview } from './overview.js';
import { sat, ink, orange, blue, gray, line } from './drawing.js';
import D from '../assets/curves.json';
const models = ['Articulated', 'Piecewise Constant Strain', 'Geometric Variable Strain'];
const positions = [358, 960, 1562];
export function framework(g) {
  const {
    text,
    path,
    ellipse,
    rect,
    layer,
    rod,
    arrow,
    node,
    flow,
    chart,
    legend,
    logo,
    roman,
    header,
    note,
  } = g;
  function title() {
    logo('soromox', 973, 150, 440, 266);
    roman('Fast, Differentiable, and Scalable Continuum Soft Robot Models', 960, 370, 60);
    roman('for Control, Optimization, and Learning', 960, 447, 60);
    const authors = [
      'Maximilian Stölzle, Solange Gribonval, Daniel Feliu-Talegon,',
      'Vito Daniele Perfetta*, Michele Martini*, Chuhan Zhang*, Johanna Probst*, Kiwan Wong*,',
      'Mohammed Tarnini, Anup Teejo Mathew, Federico Renda,',
      'Daniela Rus† and Cosimo Della Santina†',
    ];
    authors.forEach((v, i) => text(v, 960, 551 + 50 * i, 37));
    text('* Equal contribution        † Joint last authors', 960, 780, 28, gray);
    // Center the visible marks, accounting for the transparent margins and Delft flame.
    logo('delft', 431, 904, 436, 238);
    logo('mit', 964, 929, 330, 108);
    logo('khalifa', 1489, 923, 457, 142);
  }
  function teaser(t) {
    header('SoRoMoX', 'Control, Planning, and Learning with Soft Robots');
    positions.forEach((x, i) => {
      roman(
        [
          'Model-Based Control',
          'Sampling-Based Motion Planning',
          'Parallel Reinforcement Learning',
        ][i],
        x,
        225,
        36,
      );
      flow(
        [
          ['Controller', 'Robot'],
          ['Arm rollouts', 'Selected plan'],
          ['Policy', 'Robots'],
        ][i],
        Math.max(0, t - 1 - i * 0.45),
        {
          x: x - 258,
          width: 516,
          y: 755,
          period: 1.45,
          loop: ['State feedback', 'Updated state', 'Policy update'][i],
          size: 30,
          h: 118,
          icons: [
            ['feedback', 'arm'],
            ['shapes', 'plan'],
            ['network', 'population'],
          ][i],
          gap: 86,
        },
      );
    });
    note(
      t < 3.6
        ? 'Control, planning and learning require repeated evaluations of soft robot dynamics.'
        : t < 7.8
          ? 'The highlighted poses show the first 150 ms of the selected plan.'
          : 'The planner selects the lowest-cost sequence and applies its first action.',
    );
  }
  function model(t) {
    header('Models', 'Control-oriented soft robot models');
    const bend = (u) => 0.98 * Math.sin(Math.max(0, u - 1) * 0.62) ** 2;
    positions.forEach((x, k) => {
      layer(sat((t - 0.65 * k) / 0.6), x - 44, 614, () => rod(k, bend(t - 0.65 * k), t - 0.65 * k));
      roman(models[k], x, 716, 42);
      layer(sat((t - 3.7 - k * 1.4) / 0.6), 0, 0, () =>
        text(
          ['Joint coordinates', 'Constant strain per segment', 'Spatial strain basis functions'][k],
          x,
          781,
          32,
          gray,
        ),
      );
    });
    layer(sat((t - 9) / 0.6), 0, 0, () => g.math('motion', 960, 896, 58));
    note('The generalized coordinates describe the deformation of the robot.');
  }
  function python(t) {
    header('A Common Python Interface', 'Kinematics, dynamics and actuation of a GVS robot');
    const rows = [
      'robot = GVS.from_segments(segments)',
      'q = jnp.zeros(robot.num_coordinates)',
      'v = jnp.zeros(robot.num_velocities)',
      'M, Cv, G = robot.dynamics_terms(q, v)',
      'J = robot.jacobian(q, robot.length)',
      'A = robot.actuation_matrix(q)',
    ];
    const u = [0, 1.1, 2.2, 3.6, 6, 8.4];
    rows.forEach((s, i) => {
      const y = 303 + i * 91 + (i > 2 ? 62 : 0);
      layer(sat((t - u[i]) / 0.42), 0, 0, () => {
        const active = t < (u[i + 1] ?? 13);
        if (active) rect(116, y - 43, 1050, 84, '#e8f3f9');
        text(s, 149, y, 42, active ? blue : ink, 'mono', 'left');
        if (i > 2) {
          arrow(
            [
              [1178, y],
              [1286, y],
            ],
            (t - u[i]) / 0.6,
          );
          text(
            ['Dynamics terms', 'Tip Jacobian', 'Actuation matrix'][i - 3],
            1316,
            y,
            42,
            ink,
            'roman',
            'left',
          );
        }
      });
    });
    layer(1, 1525, 526, () => {
      rod(2, 0.59 + 0.26 * Math.sin(t));
    });
    note(
      t < 3.6
        ? 'The strain basis in each segment determines how the backbone can deform.'
        : t < 6
          ? 'One call returns the inertia matrix, Coriolis and centrifugal forces, and gravity.'
          : t < 8.4
            ? 'The tip Jacobian maps generalized velocities to the tip twist.'
            : 'The actuation matrix maps control inputs to generalized forces.',
    );
  }
  function compile(t) {
    if (t < 2 * evaluationSeconds) return evaluation(g, t);
    header('Computational Capabilities and Performance', 'Sequential simulation on the CPU');
    let u = t - 2 * evaluationSeconds,
      j = Math.min(3, Math.floor(u / 3));
    legend('SoRoSim', 185, 938, blue, [12, 8]);
    legend('SoRoMoX', 501, 938, orange);
    roman('Speedup relative to SoRoSim', 1354, 276, 49);
    [26.4, 10.8, 5.4, 6.8].forEach((n, i) => {
      const y = 390 + i * 143,
        a = sat((u - 3 * i) / 1.1);
      text(
        ['Planar PCS', 'Spatial PCS', 'Complex GVS', 'Tendon-driven GVS'][i],
        949,
        y,
        36,
        j === i ? blue : ink,
        '500',
        'left',
      );
      rect(949, y + 36, 716, 26, '#e8edf0');
      rect(949, y + 36, (716 * n * a) / 26.4, 26, j === i ? blue : '#82a9bf');
      if (a > 0) text(n.toFixed(1) + '×', 1796, y + 49, 40, ink, '500', 'right');
    });
    note('SoRoMoX simulates the planar PCS model 26.4 times faster than SoRoSim.');
  }
  function autodiff(t) {
    header(
      'Computational Capabilities and Performance',
      'Automatic differentiation of a simulation',
    );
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
  function parallel(t) {
    header('Computational Capabilities and Performance', 'Parallel simulation on the GPU');
    const a = Math.min(10, Math.max(0, (t - 3.6) / 1.05));
    const k = Math.floor(a);
    // Pause at each measured point. Hide the readout between samples.
    const step = a - k;
    const move = sat((step - 0.68) / 0.32);
    const opacity = k === 10 ? 1 : sat(Math.min(k === 0 ? 1 : step / 0.12, (0.68 - step) / 0.12));
    chart({
      x: 1136,
      y: 334,
      w: 654,
      h: 372,
      title: 'Relative aggregate throughput',
      xt: [0, 2, 4, 6, 8, 10],
      format: (i) => String(2 ** i),
      yt: [0, 200, 400, 600, 800],
      label: 'Parallel rollouts',
      lines: [[D.throughput, blue]],
      until: k + move,
    });
    layer(opacity, 0, 0, () => roman(D.throughput[k].toFixed(1) + '×', 1468, 878, 85, blue));
    note('The GVS benchmark compares aggregate throughput with a single GPU rollout.');
  }
  return {
    title,
    credits: title,
    teaser,
    framework: overview(g),
    models: model,
    python,
    compile,
    autodiff,
    parallel,
  };
}
