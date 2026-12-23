# SoRoMoX supplementary video

The final video is `video/SoRoMoX.mp4`, a six-minute silent film at 1920 × 1080
and 30 fps. This repository contains the HyperFrames project, plot data and
policy replays. The 15 simulation clips and the final MP4 are generated locally.

[Scenes](#scenes) · [Source index](SOURCES.md) · [Regenerate the clips](#regenerate-the-simulation-clips)

## Preview the framework overview

Use Node.js 24, npm, Chrome, FFmpeg and ffprobe. Set `CHROME` to the browser
executable if it is installed outside its usual location. From the repository
root, run the following commands to preview the overview without simulation clips.

```sh
cd video
npm ci
npm run test:sources
npm run render -- framework
```

Open `video/outputs/framework.mp4`. The source checks verify the scene times
below, the clip manifest, renderer imports and CPU timing data.

## Prepare the media

[Regenerate the simulation clips](#regenerate-the-simulation-clips) or restore
an existing archive. To restore the archive, run these commands from the
repository root. The checksums identify the exact recordings used for this cut.
Rendering on different hardware can produce different files.

```sh
tar -xzf /path/to/SoRoMoX-clips.tar.gz
shasum -a 256 -c video/clips.sha256
```

## Edit and render

After installing the dependencies and preparing the clips, run these commands
from the repository root.

```sh
cd video
npm test
npm run render
```

HyperFrames renders each scene into `video/outputs/`. The closing credits
reuse the opening title. FFmpeg joins the scenes into `video/SoRoMoX.mp4`.
To verify playback, the title reprise, the force comparison and all three QR
codes, run `uv run --no-sync python video/scripts/verify_paper_video.py` from the
repository root after the [Python setup](../README.md#setup).

For editing, run these commands in `video/`.

- `npm run preview` opens the project in HyperFrames Studio.
- `npm run render -- planning` renders just the planning scene.
- `npm run render -- planning join` also updates the film using the other
  scenes from a previous full render.
- `WORKERS=1 npm run render` limits the full render to one worker.

## Scenes

Use the scene ID with `npm run render -- <scene>`. The [source index](SOURCES.md)
links each plot, diagram and simulation clip to its code. In the diagrams,
blue arrows show forward signals and dashed coral arrows show gradients.
Green denotes references, gold denotes measurements and purple denotes
constraints. Plots have their own legends.

| Start | Scene ID | Content |
| --- | --- | --- |
| 0:00 | `title` | Paper title, authors and institutional logos |
| 0:08 | `teaser` | Model-based control, sampling-based motion planning and parallel reinforcement learning |
| 0:20 | `provides` | Section II. Control-oriented soft robot models |
| 0:24 | `framework` | Model families, computational capabilities and application case studies |
| 0:34 | `models` | Backbone deformation in articulated, PCS and GVS models |
| 0:52 | `interface` | Section III. A common Python interface |
| 0:56 | `python` | GVS tip Jacobian, dynamics terms and actuation matrix |
| 1:08 | `performance` | Section IV. Computational capabilities and performance |
| 1:12 | `compile` | JAX compilation, Warp CUDA graph capture (1:24) and sequential CPU simulation against SoRoSim (1:36) |
| 1:48 | `autodiff` | Reverse differentiation through a rollout and analytical dynamics derivatives |
| 2:09 | `parallel` | Parallel simulations of helicoidal robots and GVS throughput on the GPU |
| 2:25 | `cases` | Section V. Application case studies |
| 2:29 | `identification` | Material identification, residual force estimation and learned residuals |
| 3:01 | `control` | Configuration feedback and the model terms used by each controller |
| 3:08 | `setpoint` | PID, potential compensation and computed torque during regulation and tracking (3:15) |
| 3:23 | `impedance` | Operational-space impedance control and tip pose tracking |
| 3:33 | `gains` | Gradients through closed-loop dynamics and PID gain optimization |
| 4:04 | `contact` | HOCLF and HOCBF constraints, sequential projections and contact force limits |
| 4:26 | `planning` | Receding-horizon planning and box and cylinder pushes with the Franka FR3 |
| 4:59 | `learning` | Parallel PPO, policy replays, return against wall time and total training time |
| 5:39 | `resources` | Package installation and QR codes for the paper, documentation and GitHub |
| 5:52 | `credits` | Opening title repeated |

## Regenerate the simulation clips

The local MP4s in `paper_results/<section>/data/video/` are the
inputs to HyperFrames. Follow the [repository setup](../README.md) and
fetch the Git LFS inputs for the gain optimization, manipulation and RL
experiments. To regenerate the geometry, use a checkout of [SoRoMoX v0.8.0](https://github.com/phi-lab-research/soromox/tree/v0.8.0)
for the helicoidal example. From the repository root, set `SOROMOX_SOURCE` to
that checkout. Set `FRANKA_ASSET` to the directory returned by
`newton.utils.download_asset("franka_emika_panda")` in the paper rendering
environment. All four planning clips use its `urdf/fr3.urdf` and
`meshes/robot_arms/fr3/visual/`. The mesh cache stays in `video/build/`.

```sh
mkdir -p video/build
export PYTHONPATH="$PWD"
uv run --no-sync python paper_results/secIVb_parallel_rollouts_gpu/code/simulate_helicoidal_robot.py "$SOROMOX_SOURCE"
uv run --no-sync python paper_results/secVa_system_identification/code/replay_parameter_and_residual_fits.py
uv run --no-sync python paper_results/secVd_control_gain_optimization/code/replay_pid_gain_optimization.py
uv run --no-sync python paper_results/secVf_sampling_based_mpc/code/export_mpc_predictions_and_execution.py
uv run --no-sync --with pycollada --with scipy python paper_results/secVf_sampling_based_mpc/code/export_franka_meshes_and_poses.py "$FRANKA_ASSET"
uv run --no-sync python paper_results/secVg_parallel_rl/code/run_rl_policy.py \
  --policy trained --num-envs 64 --game-time 50 --control-fps 15 --seed 40 \
  --trajectory-output video/build/population_50s.npz --force
uv run --no-sync python video/scripts/export_clip_inputs.py
uv run --no-sync python video/scripts/export_plot_series.py
(cd video && npm run shots)
```

The command above renders the 14 Three.js clips. The GPU grid uses the
paper’s Newton RTX studio. Render it separately
on a CUDA host with Newton 1.8, Warp 1.19, OVRTX 0.7 and Pillow.
From the repository root, use the poses exported by `simulate_helicoidal_robot.py`.
The second pass uses OpenCV and NumPy on the original PNGs. It retains the
RTX robot pixels and replaces the neutral background with a fixed studio
gradient. Soft contact shadows follow the projected mount footprints and
fade in over seven frames. Both passes share the camera and grid geometry.

```sh
bash paper_results/secIVb_parallel_rollouts_gpu/code/render_helicoidal_grid_clip.sh
```

To rebuild individual clips, use their [filenames](SOURCES.md#simulation-clips)
without the `.mp4` extension. For example, from `video/` run
`npm run shots -- pid_gain_iterations mpc_replanning_cycle` to render the gain
optimization and replanning clips. FFmpeg encodes the simulation clips at
24 fps. HyperFrames places them on the 30 fps timeline alongside the plots
and diagrams.

## Interpreting the results

- **CPU and GPU**. The CPU bars use the ratio of recorded SoRoSim and
  SoRoMoX runtimes. Both backbones use the same simulation times. The grid
  repeats the simulation of a helicoidal robot with three modules.
  The chart uses the separate single-segment GVS
  throughput benchmark, normalized to one GPU rollout.
- **Identification**. The material fit uses the eight calibration inputs and
  checks all 100 losses against the archive. The animation shows iterations 0–70.
  For input 18, the force fit shows the best estimate through iteration 100.
  Playback accelerates through the initial plateau. The synchronized
  error trace measures marker RMSE on this input alone. This independent refit agrees
  with the saved fitted marker coordinates to within 1 mm. The final neural prediction and
  all four pooled RMSEs use the original 22-configuration evaluation.
- **Control**. The three controllers share a 30 s reference. The comparison plays
  two excerpts at real time, 1–8 s for regulation and 20–28 s for tracking.
  The plots use the original simulation clock. The reported tracking RMSEs
  cover the entire 15–30 s tracking phase. In `video/`, run
  `npm run shots -- regulation_and_tracking_comparison` followed by
  `npm run render -- setpoint` to regenerate the comparison. The operational
  example uses the archived two-segment trajectory. Its tip positions are checked
  against the recorded poses. The tracking, planning and learning scenes share
  the Three.js studio, with colors taken from the paper palette. Gain responses at iterations
  0, 1, 4, 15 and 99 come from the same optimization run. The script checks
  each loss and the final state history. Both controllers restart at the same
  physical time for each comparison. The gradient diagram shows the first 300 ms
  after one gain update. Four orthographic views share a camera and scale.
  Each advances by 100 ms and holds at its labelled time. The white marker
  denotes the tip and the green ring its target. The reported errors use
  3D positions before projection. The state includes
  configuration, velocity and the controller integral. Each transition integrates
  the full closed loop between samples, so its derivatives include the controller
  evaluations inside the integrator. The reverse pass adds the local loss gradient
  to the contribution from later samples. The impedance law follows the
  [operational space impedance controller in Section 2.3 of Stölzle (2025)](https://repository.tudelft.nl/file/File_dc3735b2-6bfe-43ce-8ddc-ed23c03b3f93#page=76).
- **Contact**. The diagram shows a schematic plane in tendon input space.
  The controller differentiates the tracking and contact conditions along the
  soft robot dynamics. It solves two quadratic programs in closed form. The
  first projects zero onto the HOCLF halfspace. The second projects the
  nominal input onto the HOCBF halfspace. This correction can sacrifice
  the HOCLF decrease condition. The plot illustrates this geometry. Its axes
  do not represent specific tendon tensions from the six-input experiment.
  The blue arm shows the High-Order Control Lyapunov Function (HOCLF)
  controller. The orange arm adds the High-Order Control Barrier Function
  (HOCBF). The force graph shades the range above 5 N in red.
  The contact comparison uses the archived shapes, forces and distances.
  When reusing the archived tendon commands, check the sign convention.
  Evaluating the SoRoMoX 0.8.0 controller at the 8,000 saved states in each
  trial reproduced the negative of `u_ts` to within 0.001 N per component.
  The film does not use `u_ts` to simulate the arm.
- **Planning**. The opening follows the recorded box push from step 4 to
  step 38 with the same three predictions as the complete pushes. The
  planning explanation begins during contact at step 7 (zero based). It
  uses the same close view and animates the full 500 ms horizon. Blue
  samples span cost ranks in the last iCEM population. They fade at
  selection, leaving the selected prediction in coral. The solid Franka
  and tentacle advance by one 50 ms control interval before replanning.
  Predicted box poses use horizontal position and yaw. The solid box
  follows the recorded pose, including height and tilt.
  Both pushes start with a full view of the Franka. The cameras move
  together from 1.45 to 5.25 seconds into the shot, then hold on the contact.
  For each selected plan, the final pushes show the Franka, tentacle and
  object at 50, 100 and 150 ms after the replan. Opacity decreases with
  prediction time. Lines trace the base, tip and object over those three steps.
  A stencil keeps the solid Franka and gold object visible where predictions
  overlap them. Predicted object faces and outlines fade in as the projected
  displacement grows from half a pixel to two pixels.
  The exporter checks the initial and first predicted states against all
  51 box and 53 cylinder transitions. The Franka FR3 follows the recorded
  and predicted tentacle mounts by inverse kinematics, using the table
  placement and flange alignment from `rendering.py`.
  The arm is for visualization only. Playback follows simulation time.
- **Learning**. Policy evaluation, simulation, rewards, rollout storage and
  the PPO update appear above a panoramic studio view. The first pass shows
  16 environments after 12 GPU updates. The full view shows 64 environments
  from the released policy. The grid repeats these trajectories into the
  distance. Both passes play robot and target motion at 5×, with the camera
  clock in film seconds. The comparison uses the first crossing of a mean
  episode return of 60, interpolated on the three plotted curves.
  The two checkpoint replays use a fixed camera. [Replay provenance](../paper_results/secVg_parallel_rl/VIDEO.md)
  explains how the new policy motions are aligned to the paper's wall clock.

## Credits

The project and institution marks identify SoRoMoX, TU Delft, MIT and
[Khalifa University](https://www.ku.ac.ae/media/visual-identity-and-branding-guidelines).
Their respective owners retain the rights to the marks. The composition
uses KaTeX Main and IBM Plex Sans and Mono from the locked npm packages.
