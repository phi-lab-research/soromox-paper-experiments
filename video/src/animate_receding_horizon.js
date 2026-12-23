import { blue, ink, orange, phase } from './drawing.js';
import { cycle } from '../../paper_results/secVf_sampling_based_mpc/code/replanning_timing.js';

export function planning(g, t) {
  const { text, roman, legend, node, arrow, note, header } = g;
  if (t >= 18) {
    header(
      'Application Case Studies     /     Sampling-Based Model Predictive Control',
      'Nonprehensile manipulation along a square path',
    );
    roman('Box', 508, 199, 40);
    roman('Cylinder', 1412, 199, 40);
    note('The predicted shapes at 50, 100 and 150 ms appear from darkest to lightest.');
    return;
  }
  header(
    'Application Case Studies     /     Sampling-Based Model Predictive Control',
    'Receding-horizon planning with a soft tentacle',
  );
  let u = t,
    k = 0;
  while (u > cycle(k)) u -= cycle(k++);
  const f = u / cycle(k);
  const j = phase(f, [0.23, 0.55, 0.72]);
  const actions = [
    'Sample tendon forces and base velocities',
    'Predict arm and object motion on the GPU',
    'Select the lowest-cost sequence',
    'Apply the first action',
  ];
  actions.forEach((s, i) => {
    const y = 281 + 151 * i;
    node('', 1465, y, 726, k < 3 && i === j, 30, i === 2 ? '#c43b16' : blue, 88);
    g.icon(['forces', 'shapes', 'plan', 'arm'][i], 1168, y, t, 0.69);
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
      ? 'The planner evaluates each candidate over a 500 ms horizon.'
      : 'The controller applies the first 50 ms of the selected plan before replanning.',
  );
}
