const sections = {
  d: 'secVd_control_gain_optimization',
  c: 'secVc_model_based_control',
  b: 'secIVb_parallel_rollouts_gpu',
  a: 'secIVa_benchmarking_sequential_cpu',
  id: 'secVa_system_identification',
  f: 'secVf_sampling_based_mpc',
  g: 'secVg_parallel_rl',
  e: 'secVe_safety_constrained_control',
};
const shot = (s, src, data, width, height, seconds) => ({
  section: sections[s],
  src,
  data,
  width,
  height,
  seconds,
});
export const shots = {
  setpoint: shot('c', 'video_setpoint', 'control', 2736, 570, 15),
  tracking: shot('c', 'video_tracking', 'tracking', 1280, 720, 10),
  shapePlans: shot('f', 'video_planning', 'horizon', 1152, 792, 10),
  receding: shot('f', 'video_planning', 'horizon', 1056, 768, 18),
  box: shot('f', 'video_planning', 'horizon', 960, 720, 15),
  cylinder: shot('f', 'video_planning', 'horizon', 960, 720, 15),
  tuning: shot('d', 'video_tuning', 'gain', 1152, 680, 16),
  contact: shot('e', 'video_barrier', 'contact', 1200, 732, 12),
  identification: shot('id', 'video_markers', 'identification', 744, 808, 26),
  agreement: shot('a', 'video_agreement', 'cpu', 840, 760, 12),
  population: shot('g', 'video_population', 'population', 1440, 656, 10),
  batching: shot('b', 'video_batch_rtx', 'helix', 960, 760, 14),
  policies: shot('g', 'video_replay', 'replay', 1280, 500, 20),
};
