# SoRoMoX video attachment

The silent attachment runs for 6 min at 1920 × 1080 and 30 fps.
Run `npm ci` and `npm run render` here to generate `Storyboard.html` and
`SoRoMoX.mp4`. Keep them together and open the HTML file for chapter
selection and replay controls. The 15 generated clips and the finished film
are local build products. This branch includes the animation source, plot
data and policy replays.

## Prepare the media

For a quick preview without simulation data, run `npm ci` and
`npm run render -- framework` in `video/`. Open `outputs/framework.mp4` to
review the animated overview.

For the full composition, [regenerate the clips](#regenerate-the-simulation-clips)
or restore the local clip archive from the repository root. The checksums
identify the exact inputs used for this cut. Regenerated clips can differ
across renderers and hardware.

```sh
tar -xzf /path/to/SoRoMoX-clips.tar.gz
shasum -a 256 -c video/clips.sha256
```

## Edit and render

Use Node 24, npm, Chrome, FFmpeg and ffprobe. Run these commands in `video/`.
Set `CHROME` to the executable path if Chrome is installed outside its usual location.

```sh
npm ci
npm test
npm run render
```

For a live preview run `npm run preview` in HyperFrames Studio. The full render builds each scene as
a separate composition, reuses the opening for the closing credits and joins
the H.264 streams. It replaces the local MP4 and chapter page. To revise one
scene after a full render, use e.g. `npm run render -- planning join`. Set
`WORKERS=1` to reduce parallel captures. To verify the encoded result from
the repository root, run `uv run python video/scripts/verify.py`.

- [Timeline](src/timeline.js) defines durations, media positions and QR destinations.
- [Framework](src/framework.js) draws the opening, models and computation.
  [Repeated model evaluations](src/evaluation.js) reads the
  [paired timing measurements](../paper_results/secIV_model_evaluation/README.md).
  [Figure 1](src/overview.js) builds the overview from animated vector shapes.
  [Section cards](src/sections.js) follow the manuscript numbering.
  Run `python3 scripts/formulas.py` with LaTeX and dvisvgm after changing equations.
  The resulting SVG paths are stored in `assets/formulas.json`.
- [Applications](src/applications.js) and [learning](src/learning.js) draw the
  experiments. The [drawing functions](src/drawing.js) share typography, plots
  and feedback diagrams. [Diagram symbols](src/symbols.js) show model operations.
  Blue arrows carry forward signals and dashed coral arrows carry gradients.
  Green denotes references, gold denotes measurements and purple denotes constraints.
  The plots use their own legends. [main.js](src/main.js) uses one seekable GSAP playhead.
- [Shot list](scripts/shots.mjs) maps each render to the experiment that owns it.
  [curves.json](assets/curves.json) lets the editor rebuild plots without Python.
  It includes 3D tip positions for the error labels in the gain diagram.
  The [Python example](scripts/example.py) defines the GVS segment and its strain basis.

## Storyboard

| Start | Scene | Visual sequence |
| --- | --- | --- |
| 0:00 | Title | SoRoMoX mark, paper title, authors and institutional logos |
| 0:08 | Three applications | Track a tip, push the box with the selected plan in view, and train a policy in parallel |
| 0:20 | Control-Oriented Soft Robot Models | Section II |
| 0:24 | Framework | Reveal the central robot models, computational capabilities and application case studies |
| 0:34 | Models | Track the centerlines of the three model families as the arm deforms |
| 0:52 | A Common Python Interface | Section III |
| 0:56 | Python | Construct a GVS model and query its tip Jacobian, dynamics terms and actuation matrix |
| 1:08 | Computational Capabilities and Performance | Section IV |
| 1:12 | Compilation | Trace a PCS model evaluation and compare eager and JIT execution |
| 1:24 | CUDA graph capture | Capture the same model's kernel sequence and compare individual launches with graph replay |
| 1:36 | CPU simulation | Compare sequential rollouts with SoRoSim |
| 1:48 | Derivatives | Propagate the state forward and sensitivities backward, insert the analytical dynamics derivative and expand the gradient into Jacobian rows |
| 2:09 | GPU | Expand the helicoidal robot grid as aggregate throughput increases |
| 2:25 | Application Case Studies | Section V |
| 2:29 | Identification | Fit material properties, fit residuals per input, then predict residual forces from the tendon forces |
| 3:01 | Model-based control | Introduce configuration feedback and the model terms available to the controller |
| 3:08 | Setpoint regulation | Compare PID feedback, potential compensation and computed torque on two setpoint changes |
| 3:15 | Trajectory tracking | Follow the moving reference and compare signed bending curvature errors |
| 3:23 | Operational-space impedance control | Show partial feedback linearization, acceleration feedforward and gravity cancellation alongside tip tracking |
| 3:33 | Gain optimization | Show four tip errors, propagate loss gradients through earlier states and update the PID gains |
| 4:04 | Contact | Derive the HOCLF and HOCBF constraints, animate the two projections and compare force and tracking error |
| 4:26 | Planning | Slow down one cycle, accelerate through replanning and show the selected plan during both full pushes with the Franka FR3 |
| 4:59 | Reinforcement learning | Show the PPO loop over an intermediate policy, fly through the trained population and compare time to the same return |
| 5:39 | Software | Installation command and QR codes for the paper, documentation and GitHub |
| 5:52 | Title | Repeat the opening frame sequence |

## Regenerate the simulation clips

The local MP4s in `paper_results/<section>/data/video/` are the
inputs to HyperFrames. To regenerate the geometry, use the repository setup
and a checkout of [SoRoMoX v0.8.0](https://github.com/phi-lab-research/soromox/tree/v0.8.0)
for the helicoidal example. From the repository root, set `SOROMOX_SOURCE` to
that checkout. Set `FRANKA_ASSET` to the directory returned by
`newton.utils.download_asset("franka_emika_panda")` in the paper rendering
environment. All four planning clips use its `urdf/fr3.urdf` and
`meshes/robot_arms/fr3/visual/`. The mesh cache stays in `video/build/`.

```sh
mkdir -p video/build
export PYTHONPATH="$PWD"
uv run python paper_results/secIVb_parallel_rollouts_gpu/code/video_helices.py "$SOROMOX_SOURCE"
uv run python paper_results/secVa_system_identification/code/video_fit.py
uv run python paper_results/secVd_control_gain_optimization/code/video_gains.py
uv run python paper_results/secVf_sampling_based_mpc/code/video_horizon.py
uv run --with pycollada --with scipy python paper_results/secVf_sampling_based_mpc/code/video_franka.py "$FRANKA_ASSET"
uv run python paper_results/secVg_parallel_rl/code/run_rl_policy.py \
  --policy trained --num-envs 64 --game-time 50 --control-fps 15 --seed 40 \
  --trajectory-output video/build/population_50s.npz --force
uv run python video/scripts/data.py
uv run python video/scripts/curves.py
cd video
npm run shots
```

The GPU grid uses the paper's Newton RTX studio. Render it separately
on a CUDA host with Newton 1.8, Warp 1.19, OVRTX 0.7 and Pillow.
From the repository root, use the poses exported by `video_helices.py`.
The second pass uses OpenCV and NumPy on the original PNGs. It retains the
RTX robot pixels and replaces the neutral background with a fixed studio
gradient. Soft contact shadows follow the projected mount footprints and
fade in over seven frames. Both passes share the camera and grid geometry.

```sh
section=paper_results/secIVb_parallel_rollouts_gpu
python "$section/code/video_batch_rtx.py" video/build/helix.npz video/build/grid-rtx --samples 64
uv run python "$section/code/video_batch_studio.py" video/build/grid-rtx video/build/grid
mkdir -p "$section/data/video"
ffmpeg -framerate 24 -i video/build/grid/%04d.png -c:v libx264 -preset fast \
  -crf 15 -pix_fmt yuv420p -movflags +faststart "$section/data/video/batching.mp4"
```

For the other clips, `npm run shots -- tuning receding` rebuilds just those
two examples. Each section defines its own camera and geometry. Three.js draws each frame at a specified
simulation time and FFmpeg encodes 24 fps source clips. HyperFrames schedules
the clips, fades, formulas, diagrams and charts. A few details matter when
interpreting the animations.

- **CPU and GPU**. The CPU comparison uses published speed ratios and
  co-timed backbone samples. The helicoidal grid repeats a simulated three-module
  example for illustration. The chart uses the separate single-segment GVS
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
  cover the entire 15–30 s tracking phase. Use `npm run shots -- setpoint`
  and `npm run render -- setpoint` to regenerate the comparison. The operational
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

The project and institution marks identify SoRoMoX, TU Delft, MIT and
[Khalifa University](https://www.ku.ac.ae/media/visual-identity-and-branding-guidelines).
Their respective owners retain the rights to the marks. The composition
uses KaTeX Main and IBM Plex Sans and Mono from the locked npm packages.
