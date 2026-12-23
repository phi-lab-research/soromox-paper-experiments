import { autodiff } from './animate_reverse_mode_speedup.js';
import { parallel } from './animate_gpu_throughput.js';
import { compile } from './animate_cpu_speedup.js';
import { overview } from './animate_framework_overview.js';
import { blue, ink, gray, sat } from './drawing.js';
const models = ['Articulated', 'Piecewise Constant Strain', 'Geometric Variable Strain'];
const positions = [358, 960, 1562];
export function framework(g) {
  const { text, roman, flow, arrow, rect, note, layer, header, logo, rod } = g;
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
      'J = robot.jacobian(q, robot.length)',
      'M, Cv, G = robot.dynamics_terms(q, v)',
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
            ['Tip Jacobian', 'Dynamics terms', 'Actuation matrix'][i - 3],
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
          ? 'The tip Jacobian maps generalized velocities to the tip twist.'
          : t < 8.4
            ? 'One call returns the inertia matrix, Coriolis and centrifugal forces, and gravity.'
            : 'The actuation matrix maps control inputs to generalized forces.',
    );
  }
  return {
    title,
    credits: title,
    teaser,
    framework: overview(g),
    models: model,
    python,
    compile: (t) => compile(g, t),
    autodiff: (t) => autodiff(g, t),
    parallel: (t) => parallel(g, t),
  };
}
