# Sources for the SoRoMoX video

Use the [storyboard](README.md#storyboard) to find a scene by time.
The [timeline](src/timeline.js) places the clips and overlays. A scene can
combine multiple clips, and one clip can appear in several scenes.

## Simulation clips

Each experiment owns its inputs and renderer in `paper_results/<section>/code/`.
The [clip manifest](scripts/clip_manifest.mjs) maps each clip ID to
`paper_results/<section>/data/video/<id>.mp4`.
Use the filename without `.mp4` as the ID for `npm run shots`. The filenames match
the [archive checksums](clips.sha256).

| Clip filename | Simulation | Inputs and replay | Renderer |
| --- | --- | --- | --- |
| `soromox_sorosim_backbones.mp4` | Backbone motion at matching simulation times | [`export_cpu_backbone_comparison.py`](../paper_results/secIVa_benchmarking_sequential_cpu/code/export_cpu_backbone_comparison.py) | [`render_soromox_sorosim_backbones.js`](../paper_results/secIVa_benchmarking_sequential_cpu/code/render_soromox_sorosim_backbones.js) |
| `helicoidal_grid.mp4` | Growing grid of helicoidal robots | [`simulate_helicoidal_robot.py`](../paper_results/secIVb_parallel_rollouts_gpu/code/simulate_helicoidal_robot.py) | [`render_helicoidal_grid_clip.sh`](../paper_results/secIVb_parallel_rollouts_gpu/code/render_helicoidal_grid_clip.sh) |
| `tendon_arm_identification.mp4` | Tendon arm and measured markers during fitting | [`replay_parameter_and_residual_fits.py`](../paper_results/secVa_system_identification/code/replay_parameter_and_residual_fits.py), [`export_marker_predictions_and_errors.py`](../paper_results/secVa_system_identification/code/export_marker_predictions_and_errors.py) | [`render_tendon_arm_identification.js`](../paper_results/secVa_system_identification/code/render_tendon_arm_identification.js) |
| `regulation_and_tracking_comparison.mp4` | Configuration regulation and tracking | [`export_regulation_and_tracking_trajectories.py`](../paper_results/secVc_model_based_control/code/export_regulation_and_tracking_trajectories.py) | [`render_regulation_and_tracking_comparison.js`](../paper_results/secVc_model_based_control/code/render_regulation_and_tracking_comparison.js) |
| `impedance_pose_tracking.mp4` | Tip pose under impedance control | [`export_regulation_and_tracking_trajectories.py`](../paper_results/secVc_model_based_control/code/export_regulation_and_tracking_trajectories.py) | [`render_impedance_pose_tracking.js`](../paper_results/secVc_model_based_control/code/render_impedance_pose_tracking.js) |
| `pid_response_snapshots.mp4` | Four states after a PID update | [`replay_pid_gain_optimization.py`](../paper_results/secVd_control_gain_optimization/code/replay_pid_gain_optimization.py) | [`render_pid_response_snapshots.js`](../paper_results/secVd_control_gain_optimization/code/render_pid_response_snapshots.js) |
| `pid_gain_iterations.mp4` | Motion at successive PID iterations | [`replay_pid_gain_optimization.py`](../paper_results/secVd_control_gain_optimization/code/replay_pid_gain_optimization.py) | [`render_pid_gain_iterations.js`](../paper_results/secVd_control_gain_optimization/code/render_pid_gain_iterations.js) |
| `contact_force_comparison.mp4` | Contact with and without the force constraint | [`export_contact_forces_and_trajectories.py`](../paper_results/secVe_safety_constrained_control/code/export_contact_forces_and_trajectories.py) | [`render_contact_force_comparison.js`](../paper_results/secVe_safety_constrained_control/code/render_contact_force_comparison.js) |
| `mpc_box_push_preview.mp4`, `mpc_replanning_cycle.mp4`, `mpc_box_push.mp4`, `mpc_cylinder_push.mp4` | Opening push, planning cycle and both complete pushes | [`export_mpc_predictions_and_execution.py`](../paper_results/secVf_sampling_based_mpc/code/export_mpc_predictions_and_execution.py), [`export_franka_meshes_and_poses.py`](../paper_results/secVf_sampling_based_mpc/code/export_franka_meshes_and_poses.py) | [`render_receding_horizon_pushes.js`](../paper_results/secVf_sampling_based_mpc/code/render_receding_horizon_pushes.js) |
| `parallel_ppo_flythrough_intermediate.mp4`, `parallel_ppo_flythrough_trained.mp4` | Fly-through during training and after training | [`run_rl_policy.py`](../paper_results/secVg_parallel_rl/code/run_rl_policy.py), [`export_ppo_rollouts_and_returns.py`](../paper_results/secVg_parallel_rl/code/export_ppo_rollouts_and_returns.py) | [`render_parallel_ppo_flythrough.js`](../paper_results/secVg_parallel_rl/code/render_parallel_ppo_flythrough.js) |
| `cpu_gpu_policy_comparison.mp4` | CPU and GPU policies at matched training times | [`replay_ppo_checkpoints.py`](../paper_results/secVg_parallel_rl/code/replay_ppo_checkpoints.py), [`export_ppo_rollouts_and_returns.py`](../paper_results/secVg_parallel_rl/code/export_ppo_rollouts_and_returns.py) | [`render_cpu_gpu_policy_comparison.js`](../paper_results/secVg_parallel_rl/code/render_cpu_gpu_policy_comparison.js) |

[Regeneration commands](README.md#regenerate-the-simulation-clips) cover the external
SoRoMoX example, Franka meshes and Newton RTX environment. The [policy replays](../paper_results/secVg_parallel_rl/VIDEO.md)
are included. Training again is optional.

After preparing the trajectories, [export_clip_inputs.py](scripts/export_clip_inputs.py)
writes the geometry to `video/build/`. Run `npm run shots -- pid_response_snapshots pid_gain_iterations` in
`video/` to rebuild those two clips with [render_simulation_clips.mjs](scripts/render_simulation_clips.mjs)
and the [Three.js studio](../paper_results/rendering/video/studio.js).
The grid script runs [`render_helicoidal_grid_frames.py`](../paper_results/secIVb_parallel_rollouts_gpu/code/render_helicoidal_grid_frames.py) and [`composite_helicoidal_grid_shadows.py`](../paper_results/secIVb_parallel_rollouts_gpu/code/composite_helicoidal_grid_shadows.py) before encoding the result with FFmpeg.

## Animated plots and diagrams

HyperFrames draws the plots in the film. [export_plot_series.py](scripts/export_plot_series.py)
collects the measurements and replay traces in [curves.json](assets/curves.json).
The JIT and CUDA graph scene reads [paired timing samples](../paper_results/secIV_model_evaluation/data/drl_lambda_dual.json)
directly. The [benchmark](../paper_results/secIV_model_evaluation/code/benchmark_pcs_jit_and_cuda_graph.py)
records both comparisons.

| Scene ID | Visual | Animation source |
| --- | --- | --- |
| `title`, `teaser`, `models`, `python`, `credits` | Title, opening examples, backbone shapes and [GVS queries](scripts/query_gvs_model.py) | [`animate_models_and_benchmarks.js`](src/animate_models_and_benchmarks.js) |
| `provides`, `interface`, `performance`, `cases` | Section titles | [`animate_section_titles.js`](src/animate_section_titles.js) |
| `framework` | Figure 1 overview | [`animate_framework_overview.js`](src/animate_framework_overview.js) |
| `compile` | JIT and CUDA graph timings, then CPU speedup over SoRoSim | [`animate_jit_and_cuda_graph.js`](src/animate_jit_and_cuda_graph.js), [`animate_cpu_speedup.js`](src/animate_cpu_speedup.js) |
| `autodiff` | Reverse pass and analytical derivative speedups | [`animate_reverse_mode_speedup.js`](src/animate_reverse_mode_speedup.js) |
| `parallel` | GPU rollout throughput | [`animate_gpu_throughput.js`](src/animate_gpu_throughput.js) |
| `identification` | Parameter loss, residual fit and marker errors | [`animate_identification_errors.js`](src/animate_identification_errors.js) |
| `control`, `setpoint` | Controller terms and curvature tracking | [`animate_application_cases.js`](src/animate_application_cases.js), [`animate_regulation_and_tracking.js`](src/animate_regulation_and_tracking.js) |
| `impedance` | Tip pose feedback and model terms | [`animate_impedance_control.js`](src/animate_impedance_control.js) |
| `gains` | Loss gradients and optimization history | [`animate_pid_gradients.js`](src/animate_pid_gradients.js), [`animate_pid_optimization_loss.js`](src/animate_pid_optimization_loss.js) |
| `contact` | Sequential projections, force and goal error | [`animate_safety_constraints.js`](src/animate_safety_constraints.js), [`animate_contact_force_and_error.js`](src/animate_contact_force_and_error.js) |
| `planning` | Replanning cycle and predicted shapes | [`animate_receding_horizon.js`](src/animate_receding_horizon.js) |
| `learning` | PPO loop, return against training time and policy replays | [`animate_parallel_ppo.js`](src/animate_parallel_ppo.js) |
| `resources` | Installation and QR codes | [`animate_software_access.js`](src/animate_software_access.js) |

## Build and review

After editing the equations, run [typeset_equations.py](scripts/typeset_equations.py)
with LaTeX and dvisvgm to regenerate [formulas.json](assets/formulas.json).
For a single scene, `npm run render -- gains` produces `outputs/gains.mp4`.
[render_paper_video.sh](scripts/render_paper_video.sh) calls
[build_hyperframes_project.mjs](scripts/build_hyperframes_project.mjs) to assemble
the scene. A full render joins the chapters and generates the
[storyboard player](scripts/build_storyboard_player.mjs).
See [Edit and render](README.md#edit-and-render) for commands and verification.
