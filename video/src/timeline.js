// Durations and clip in-points are in seconds. Layout uses a 1920 × 1080 stage.
const clip = (id, start, duration, x, y, w, h) => ({ id, start, duration, x, y, w, h });
export const evaluationSeconds = 12;
export const timeline = [
  ['title', 8],
  [
    'teaser',
    12,
    [
      clip('impedance_pose_tracking', 1, 10, 70, 264, 576, 396),
      clip('mpc_box_push_preview', 1, 10, 672, 264, 576, 396),
      clip('parallel_ppo_flythrough_trained', 1, 10, 1274, 264, 576, 396),
    ],
  ],
  ['provides', 4],
  ['framework', 10],
  ['models', 18],
  ['interface', 4],
  ['python', 12],
  ['performance', 4],
  [
    'compile',
    2 * evaluationSeconds + 12,
    [clip('soromox_sorosim_backbones', 2 * evaluationSeconds, 12, 70, 188, 798, 722)],
  ],
  ['autodiff', 21],
  ['parallel', 16, [clip('helicoidal_grid', 2, 14, 70, 184, 920, 728)]],
  ['cases', 4],
  ['identification', 32, [clip('tendon_arm_identification', 6, 26, 70, 182, 688, 748)]],
  ['control', 7],
  ['setpoint', 15, [clip('regulation_and_tracking_comparison', 0, 15, 48, 352, 1824, 380)]],
  ['impedance', 10, [clip('impedance_pose_tracking', 0, 10, 70, 206, 954, 537)]],
  [
    'gains',
    31,
    [
      clip('pid_response_snapshots', 0, 15, 70, 445, 1780, 232),
      clip('pid_gain_iterations', 15, 16, 70, 286, 1064, 628),
    ],
  ],
  ['contact', 22, [clip('contact_force_comparison', 10, 12, 64, 264, 1040, 634)]],
  [
    'planning',
    33,
    [
      clip('mpc_replanning_cycle', 0, 18, 70, 188, 1012, 736),
      clip('mpc_box_push', 18, 15, 70, 232, 876, 658),
      clip('mpc_cylinder_push', 18, 15, 974, 232, 876, 658),
    ],
  ],
  [
    'learning',
    40,
    [
      clip('parallel_ppo_flythrough_intermediate', 0, 7, 70, 527, 1780, 426),
      clip('parallel_ppo_flythrough_trained', 7, 8, 70, 162, 1780, 802),
      clip('cpu_gpu_policy_comparison', 15, 20, 62, 336, 1036, 404),
    ],
  ],
  ['resources', 13],
  ['credits', 8],
].map(([name, duration, clips = []]) => ({ name, duration, clips }));
export function sequence(key) {
  let start = 0;
  const scenes = timeline
    .filter((s) => !key || s.name === key)
    .map((s) => {
      const entry = { ...s, start };
      start += s.duration;
      return entry;
    });
  if (!scenes.length) throw Error('Unknown scene ' + key);
  return { scenes, duration: start };
}
export const urls = [
  'https://arxiv.org/abs/2608.06650',
  'https://phi-lab-research.github.io/soromox/',
  'https://github.com/phi-lab-research/soromox',
];
