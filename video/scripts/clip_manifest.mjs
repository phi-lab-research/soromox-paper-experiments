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
const push = (object, view, width, height, seconds) => ({
  ...shot(planning, 'render_receding_horizon_pushes.js', 'horizon', width, height, seconds),
  franka: true,
  options: { object, view },
});
const flythrough = (data, width, height, seconds) => ({
  ...shot(learning, 'render_parallel_ppo_flythrough.js', data, width, height, seconds),
  options: { strip: data === 'intermediate' },
});

export const shots = {
  soromox_sorosim_backbones: shot(cpu, 'render_soromox_sorosim_backbones.js', 'cpu', 840, 760, 12),
  helicoidal_grid: shot(gpu, 'render_helicoidal_grid_clip.sh', 'helix', 960, 760, 14),
  tendon_arm_identification: shot(
    identification,
    'render_tendon_arm_identification.js',
    'identification',
    744,
    808,
    26,
  ),
  regulation_and_tracking_comparison: shot(
    control,
    'render_regulation_and_tracking_comparison.js',
    'control',
    2736,
    570,
    15,
  ),
  impedance_pose_tracking: shot(
    control,
    'render_impedance_pose_tracking.js',
    'tracking',
    1280,
    720,
    10,
  ),
  pid_response_snapshots: {
    ...shot(gains, 'render_pid_response_snapshots.js', 'gain', 2670, 348, 15),
    orthoHeight: 0.135,
  },
  pid_gain_iterations: shot(gains, 'render_pid_gain_iterations.js', 'gain', 1152, 680, 16),
  contact_force_comparison: shot(
    contact,
    'render_contact_force_comparison.js',
    'contact',
    1200,
    732,
    12,
  ),
  mpc_box_push_preview: push('box', 'preview', 1152, 792, 10),
  mpc_replanning_cycle: push('box', 'replanning', 1056, 768, 18),
  mpc_box_push: push('box', 'full', 960, 720, 15),
  mpc_cylinder_push: push('cylinder', 'full', 960, 720, 15),
  parallel_ppo_flythrough_intermediate: flythrough('intermediate', 1780, 426, 7),
  parallel_ppo_flythrough_trained: flythrough('population', 1440, 656, 10),
  cpu_gpu_policy_comparison: shot(
    learning,
    'render_cpu_gpu_policy_comparison.js',
    'replay',
    1280,
    500,
    20,
  ),
};
