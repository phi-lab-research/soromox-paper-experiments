// Durations and clip in-points are in seconds. Layout uses a 1920 × 1080 stage.
const clip = (id, start, duration, x, y, w, h) => ({ id, start, duration, x, y, w, h });
export const evaluationSeconds = 12;
export const timeline = [
  ['title', 8],
  [
    'teaser',
    12,
    [
      clip('tracking', 1, 10, 70, 264, 576, 396),
      clip('shapePlans', 1, 10, 672, 264, 576, 396),
      clip('population', 1, 10, 1274, 264, 576, 396),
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
    [clip('agreement', 2 * evaluationSeconds, 12, 70, 188, 798, 722)],
  ],
  ['autodiff', 21],
  ['parallel', 16, [clip('batching', 2, 14, 70, 184, 920, 728)]],
  ['cases', 4],
  ['identification', 32, [clip('identification', 6, 26, 70, 182, 688, 748)]],
  ['control', 7],
  ['setpoint', 15, [clip('setpoint', 0, 15, 48, 352, 1824, 380)]],
  ['impedance', 10, [clip('tracking', 0, 10, 70, 206, 954, 537)]],
  [
    'gains',
    31,
    [clip('response', 0, 15, 70, 445, 1780, 232), clip('tuning', 15, 16, 70, 286, 1064, 628)],
  ],
  ['contact', 22, [clip('contact', 10, 12, 64, 264, 1040, 634)]],
  [
    'planning',
    33,
    [
      clip('receding', 0, 18, 70, 188, 1012, 736),
      clip('box', 18, 15, 70, 232, 876, 658),
      clip('cylinder', 18, 15, 974, 232, 876, 658),
    ],
  ],
  [
    'learning',
    40,
    [
      clip('intermediate', 0, 7, 70, 527, 1780, 426),
      clip('population', 7, 8, 70, 162, 1780, 802),
      clip('policies', 15, 20, 62, 336, 1036, 404),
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
