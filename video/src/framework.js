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
    logo('soromox', 960, 157, 464, 286);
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
    logo('delft', 431, 922, 425, 216);
    logo('mit', 964, 928, 332, 108);
    logo('khalifa', 1484, 928, 436, 140);
  }
  function teaser(t) {
    header('SoRoMoX', 'Control, optimization, and learning');
    positions.forEach((x, i) => {
      roman(['Trajectory tracking', 'Contact planning', 'Reinforcement learning'][i], x, 246, 44);
      flow(
        [
          ['Controller', 'Robot'],
          ['Rollouts', 'Plan'],
          ['Policy', 'Robots'],
        ][i],
        Math.max(0, t - 1 - i * 0.45),
        {
          x: x - 258,
          width: 516,
          y: 742,
          period: 1.45,
          loop: ['State feedback', 'Updated state', 'Policy update'][i],
          size: 30,
          h: 82,
          gap: 86,
        },
      );
    });
    note('Each task requires repeated evaluation of soft robot dynamics.');
  }
  function model(t) {
    header('Models', 'Control-oriented soft robot models');
    positions.forEach((x, k) => {
      layer(sat((t - 0.65 * k) / 0.6), x - 44, 614, () =>
        rod(k, 0.61 - 0.38 * Math.cos((t - 0.65 * k) * 0.98)),
      );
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
    header('Getting Started and User Interface', 'A common Python interface');
    const rows = [
      'robot = PCS.from_links(links)',
      'q = jnp.zeros(robot.num_coordinates)',
      's_tip = robot.segment_length.sum()',
      'M = robot.inertia_matrix(q)',
      'J = robot.jacobian(q, s_tip)',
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
            ['Inertia matrix', 'Tip Jacobian', 'Actuation matrix'][i - 3],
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
      rod(1, 0.58 + 0.32 * Math.sin(t));
    });
    note('Controllers can query individual model terms at any configuration.');
  }
  function graph(t, y, warp) {
    if (t < 0) return;
    const col = warp ? '#08785b' : blue;
    const title = warp
      ? 'Warp     CUDA graph capture for GVS dynamics'
      : 'JAX     Just-in-time compilation of PCS kinematics';
    const names = warp
      ? ['Sample strain|along the rod', 'Propagate body|velocities', 'Assemble inertia|and forces']
      : ['Evaluate segment|strains', 'Compute segment|transforms', 'Compose|transforms'];
    const outputs = warp ? ['Dynamics terms', 'terms'] : ['Tip pose', 'tip'];
    const pass = t < 3.35 ? t / 0.8 : ((t - 3.35) % 1.85) * 2.3;
    layer(sat(t / 0.3), 0, 0, () => {
      g.miniature(183, y + 125, warp ? 2 : 1, 0.62 - 0.34 * Math.cos(t * 1.7));
      text(title, 376, y - 145, 38, ink, '600', 'left');
      g.math(warp ? 'state' : 'configuration', 403, y, 47);
      const x0 = 523,
        dx = 344,
        w = 280;
      const progress = sat((t - 2.3) / 0.83);
      if (progress > 0) {
        // Close the boundary around the sequence before replay.
        for (const sign of [-1, 1]) {
          const x = 1008,
            y1 = y - 78;
          path(
            [
              [x, y1],
              [x + sign * 515 * sat(progress * 2.4), y1],
              [x + sign * 515 * sat(progress * 2.4), y1 + 156 * sat((progress - 0.42) / 0.16)],
              [
                x + sign * 515 * (1 - sat((progress - 0.58) / 0.42)) * sat(progress * 2.4),
                y1 + 156 * sat((progress - 0.42) / 0.16),
              ],
            ],
            col,
            3,
          );
        }
      }
      names.forEach((s, i) => {
        const x = x0 + i * dx;
        arrow(
          [
            [i ? x - dx + w : 463, y],
            [x - 3, y],
          ],
          pass - i,
          col,
        );
        node(s, x + w / 2, y, w, pass > i + 0.35 && pass < i + 1.7, 31, col, 106);
      });
      arrow(
        [
          [1491, y],
          [1582, y],
        ],
        pass - 3,
        col,
      );
      text(outputs[0], 1707, y - 32, 32, gray);
      g.math(outputs[1], 1707, y + 37, 48);
      text(
        t < 2.3
          ? warp
            ? 'Launch dynamics kernels'
            : 'Trace forward kinematics'
          : t < 3.35
            ? warp
              ? 'Capture CUDA graph'
              : 'Compile numerical operations'
            : warp
              ? 'Replay the graph for each new state'
              : 'Evaluate the compiled function for each new configuration',
        1008,
        y + 128,
        31,
        col,
      );
    });
  }
  function compile(t) {
    if (t < 11) {
      header('Computational Performance Evaluation', 'Compiling soft robot kinematics and dynamics');
      graph(t, 370, false);
      graph(t - 5.6, 765, true);
      note(
        t < 5.6
          ? 'The tip pose follows from the product of the segment transforms.'
          : 'Warp reuses the kernel sequence as the strain and velocity change.',
      );
      return;
    }
    header('Computational Performance Evaluation', 'Sequential simulation on the CPU');
    let u = t - 11,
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
    header('Computational Performance Evaluation', 'Automatic differentiation of a simulation');
    const xs = [236, 705, 1190, 1660];
    const labels = ['Inputs', 'Forward dynamics', 'Integration', 'Loss'];
    xs.forEach((x, i) => {
      node(labels[i], x, 340, 334, i === 1 && t >= 8, 34);
      g.math(['inputs', 'dynamics', 'trajectory', 'loss'][i], x, 226, 52);
      if (i < 3)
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
        'Reverse mode propagates sensitivities from the loss to the inputs.',
        1080,
        549,
        34,
        '#b93816',
      ),
    );
    layer(sat((t - 8) / 0.5), 0, 0, () => {
      node('Analytical derivative', 705, 476, 330, true, 27, blue, 60);
      g.math('gradients', 240, 548, 38);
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
      text('Full state Jacobian', 1510, 666, 39);
      text('Forward mode speedup over JAX', 1510, 730, 31, gray);
      roman('PCS   27.3×     GVS   28.3×', 1510, 820, 43, blue);
    });
    note(
      t < 3.6
        ? 'Forward simulation maps parameters, inputs, and the initial state to a scalar loss.'
        : t < 8
          ? 'The chain rule gives the loss gradient through every integration step.'
          : t < 14
            ? 'JAX composes the analytical derivative with the remaining automatic derivatives.'
            : 'Rollout loss gradients and Jacobian products accelerate by about 1.2–1.8×.',
    );
  }
  function parallel(t) {
    header('Computational Performance Evaluation', 'Parallel simulation on the GPU');
    const a = Math.min(10, Math.max(0, (t - 3.6) / 1.05));
    const k = Math.floor(a);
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
      until: a,
    });
    roman(D.throughput[k].toFixed(1) + '×', 1468, 878, 85, blue);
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
