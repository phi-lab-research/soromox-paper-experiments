"""Match new PPO replays to episode counts from the published wall clocks.

Run only with locally trained, trusted SB3 checkpoints. The resulting NPZ
contains plain numeric arrays and checkpoint digests, never pickled policies.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
MINUTES = (0, 3, 6, 10, 20)
UPDATE = 12_800
DEVICES = ("cpu", "gpu")


def budgets(root=DATA / "reward_logs", minutes=MINUTES):
    """Estimate completed updates from completed episodes, ignoring partial episodes."""
    counts = []
    for pattern in ("SoRoMoX-CPU/*.csv", "SoRoMoX-GPU-RTX4070/*512_envs*.csv"):
        files = sorted(root.glob(pattern))
        if len(files) != 2:
            raise ValueError(f"Expected both paper runs in {root}/{pattern}")
        runs = []
        for path in files:
            seconds = np.loadtxt(path, skiprows=1, delimiter=",", usecols=0)
            if np.any(np.diff(seconds) < 0):
                raise ValueError(path)
            runs.append(
                np.searchsorted(seconds, np.asarray(minutes) * 60, side="right")
            )
        # Eight completed 7 s episodes at 15 Hz per logged record.
        counts.append((np.mean(runs, axis=0) * 8 * 105 // UPDATE).astype(int))
    return np.column_stack(counts)


def checkpoint(folder, device, updates):
    # SB3 calls _on_step BEFORE updating PPO. Weights saved at the end of
    # batch n+1 have completed n updates. Pair them with stats at batch n.
    d = folder / device
    if device == "cpu" and updates == 2:
        return d / "ppo_model.zip", d / "env_vecnormalize.pkl"
    weights = d / f"ppo_model_step_{(updates + 1) * UPDATE}.zip"
    stats = d / f"env_vecnormalize_step_{updates * UPDATE}.pkl" if updates else None
    return weights, stats


def simulate(folder, counts):
    from run_rl_policy import ParallelSoromoxEnv, extract_q_batch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    env = ParallelSoromoxEnv(num_envs=1, game_time=7.0, seed=40, backend="jax")
    initial_obs = env.reset()
    initial_state = env._env_states
    cache = {}

    def rollout(device, n):
        if (device, n) in cache:
            return cache[device, n]
        weights, stats = checkpoint(folder, device, n)
        model = PPO.load(weights, device="cpu")
        normalizer = VecNormalize.load(str(stats), env) if stats else None
        if normalizer:
            normalizer.training = False
        env._env_states = initial_state
        obs = initial_obs
        states = []
        for step in range(106):
            states.append(
                (extract_q_batch(env)[0], np.array(env._env_states.ball_pos[0]))
            )
            if step == 105:
                break
            policy_input = normalizer.normalize_obs(obs) if normalizer else obs
            actions, _ = model.predict(policy_input, deterministic=True)
            env._env_states, obs, *_, invalid = env._step_batch(
                env._env_states, actions
            )
            if bool(invalid[0]):
                raise ValueError(f"Invalid observation at step {step}")
            obs = np.asarray(obs, dtype=np.float32)
        print(device, n, weights, flush=True)
        cache[device, n] = (
            *map(np.stack, zip(*states)),
            *[
                hashlib.sha256(p.read_bytes()).hexdigest() if p else ""
                for p in (weights, stats)
            ],
        )
        return cache[device, n]

    tables = [[rollout(d, n) for d, n in zip(DEVICES, row)] for row in counts]
    env.close()
    out = {
        key: np.array([[item[j] for item in row] for row in tables])
        for j, key in enumerate(["q", "ball", "policy_sha256", "normalizer_sha256"])
    }
    np.testing.assert_allclose(
        out["ball"], np.broadcast_to(out["ball"][0, 0], out["ball"].shape)
    )
    if not np.isfinite(out["q"]).all():
        raise ValueError("Non-finite replay")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--logs", type=Path, default=DATA / "reward_logs")
    parser.add_argument(
        "--output", type=Path, default=DATA / "traj/video_policy_replays.npz"
    )
    args = parser.parse_args()
    counts = budgets(args.logs)
    print("Estimated completed updates", counts, flush=True)
    np.savez_compressed(
        args.output,
        minutes=MINUTES,
        updates=counts,
        devices=DEVICES,
        **simulate(args.checkpoints, counts),
    )
