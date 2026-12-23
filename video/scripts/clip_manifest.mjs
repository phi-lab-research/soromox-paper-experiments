// Clip IDs are also the filenames in each experiment's data/video archive.
const cpu = 'secIVa_benchmarking_sequential_cpu';
const gpu = 'secIVb_parallel_rollouts_gpu';
const identification = 'secVa_system_identification';
const control = 'secVc_model_based_control';
const gains = 'secVd_control_gain_optimization';
const contact = 'secVe_safety_constrained_control';
const planning = 'secVf_sampling_based_mpc';
const learning = 'secVg_parallel_rl';

const shot = (section, renderer, data, width, height, seconds) => ({
  section,
  renderer,
  data,
  width,
  height,
  seconds,
});
const push = (width, height, seconds) => ({
  ...shot(planning, 'render_receding_horizon_pushes.js', 'horizon', width, height, seconds),
  franka: true,
});
const flythrough = (data, width, height, seconds) =>
  shot(learning, 'render_parallel_ppo_flythrough.js', data, width, height, seconds);

export const shots = {
  agreement: shot(cpu, 'render_soromox_sorosim_backbones.js', 'cpu', 840, 760, 12),
  batching: shot(gpu, 'render_helicoidal_grid_clip.sh', 'helix', 960, 760, 14),
  identification: shot(
    identification,
    'render_tendon_arm_identification.js',
    'identification',
    744,
    808,
    26,
  ),
  setpoint: shot(control, 'render_regulation_and_tracking_comparison.js', 'control', 2736, 570, 15),
  tracking: shot(control, 'render_impedance_pose_tracking.js', 'tracking', 1280, 720, 10),
  response: {
    ...shot(gains, 'render_pid_response_snapshots.js', 'gain', 2670, 348, 15),
    orthoHeight: 0.135,
  },
  tuning: shot(gains, 'render_pid_gain_iterations.js', 'gain', 1152, 680, 16),
  contact: shot(contact, 'render_contact_force_comparison.js', 'contact', 1200, 732, 12),
  shapePlans: push(1152, 792, 10),
  receding: push(1056, 768, 18),
  box: push(960, 720, 15),
  cylinder: push(960, 720, 15),
  intermediate: flythrough('intermediate', 1780, 426, 7),
  population: flythrough('population', 1440, 656, 10),
  policies: shot(learning, 'render_cpu_gpu_policy_comparison.js', 'replay', 1280, 500, 20),
};
