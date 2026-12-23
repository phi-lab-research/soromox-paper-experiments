# Policy replays in the video attachment

[Training curves](code/export_ppo_rollouts_and_returns.py) read the archived reward logs used
by the paper and reuse the sampling, smoothing and two-run average from
[rl_training_curves.py](code/rl_training_curves.py). Its aggregate time grid
is already in minutes. The plot uses PyElastica CPU, SoRoMoX CPU and
SoRoMoX GPU with 512 environments. The final comparison is end-to-end
training time across the published configurations.

The paired motions are deterministic replays of **new training runs**.
The archive did not include intermediate policies from the timed runs.
The displayed minutes come only from the archived logs. The new runs supply
the behavior of policies at comparable training budgets. A replay is not a
sample of the return plotted at that instant.

## Comparing learning progress

The replay panel compares elapsed time at the same mean episode return.
The reference level of 60 is a tick on the early training plot and is
reached by all three curves. Linear interpolation at the first crossing
gives 17.6 min for SoRoMoX GPU, 95.8 min for PyElastica CPU and 214.7 min
for SoRoMoX CPU. The approximately 12× ratio compares the two SoRoMoX
training configurations at that return. The subsequent 8× comparison uses
total training time for SoRoMoX GPU versus PyElastica CPU.

## Panoramic rollout

The PPO diagram uses the GPU policy after 12 updates. The weights and
normalization statistics match the 10 min replay by SHA-256. The file
`data/traj/video_intermediate.json` contains strains and target positions
for 16 environments at 15 Hz. It covers 35 s, which the camera shows in
7 s. The source data suffice to regenerate the clip without the checkpoints.

To replace this excerpt with a new run, set `work` to the output directory
from the training commands below. Run from the repository root.

```sh
export PYTHONPATH="$PWD"
code=paper_results/secVg_parallel_rl/code
uv run python "$code/run_rl_policy.py" --policy trained \
  --model-path "$work/gpu/ppo_model_step_166400.zip" \
  --vecnormalize-path "$work/gpu/env_vecnormalize_step_153600.pkl" \
  --num-envs 16 --game-time 35 --control-fps 15 --seed 40 \
  --trajectory-output video/build/intermediate.npz
uv run python "$code/export_ppo_rollouts_and_returns.py" --archive-intermediate video/build/intermediate.npz
(cd video && npm run shots -- parallel_ppo_flythrough_intermediate)
```

## Aligning the clocks

At each budget, count the archived SoRoMoX records up to that time in each
run. Each record represents eight completed episodes at 15 Hz for seven
seconds. Average the two counts, multiply by 840 and round down to completed
PPO updates of 12,800 interactions. This estimates training progress from
completed episodes, excluding partial episodes. It cannot recover exact
update times between records, particularly when many episodes end together.

| Paper time (min) | CPU updates | GPU updates |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 3 | 0 | 4 |
| 6 | 0 | 8 |
| 10 | 1 | 12 |
| 20 | 2 | 27 |

The callback saves the policy before the PPO update. Thus the policy with
four completed updates is saved during batch five, and is paired with the
observation statistics at the end of batch four. The initial replay uses
the initial weights and raw observations. For the last CPU point the final
save already includes the second update. The evaluation reuses one target
and initial state for every policy, with seed 40. The same 7 s interval
plays in 4 s at each budget. The 20 min comparison then expands to the full
recorded training duration.

[video_policy_replays.npz](data/traj/video_policy_replays.npz) stores the
budgets, completed update estimates, device names, configurations, target
positions and SHA-256 digests of the input checkpoints and normalization
files. The motion arrays are indexed by budget, device, time and coordinate.
The film can be rebuilt directly from this file.

## Repeat the experiment

Use a fresh output directory. The replay runs used SoRoMoX 0.8.0, JAX
0.12.2, Warp 1.20.1, Stable-Baselines3 2.9.2, Gymnasium 1.4.0 and PyTorch
2.16.0 with Python 3.12. The GPU run needs the Warp and CUDA extras.
From this section directory, run the two training commands on a CPU and a
CUDA device respectively. The scripts may produce slightly different
policies across platforms.

```sh
work=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES="" python code/train.py --device cpu --num-envs 2 \
  --n-steps 6400 --seed 0 --total-timesteps 25600 --checkpoint-freq 12800 \
  --checkpoint-dir "$work/cpu" --save-dir "$work/cpu" --reward-csv "$work/cpu/return.csv"
python code/train.py --device gpu --num-envs 512 --n-steps 25 --seed 0 \
  --total-timesteps 358400 --checkpoint-freq 12800 --checkpoint-dir "$work/gpu" \
  --save-dir "$work/gpu" --reward-csv "$work/gpu/return.csv"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python code/replay_ppo_checkpoints.py "$work" \
  --output "$work/video_policy_replays.npz"
```

Point the replay export at the chosen NPZ in `data/traj/`, then follow the
[video build instructions](../../video/README.md). Use only trusted local
training output when loading SB3 policies or normalization objects.
