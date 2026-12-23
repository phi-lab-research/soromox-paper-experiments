"""Use the Figure 14 processing and measured time axes, even for the replay cut."""

import argparse
import json
from pathlib import Path

import numpy as np
import rl_training_curves as curves

from paper_results.rendering.video_data import BUILD, pcs, save


DATA = Path(__file__).resolve().parents[1] / "data"
STRIP = DATA / "traj/video_intermediate.json"


def archive_intermediate(rollout):
    """Keep only the strains and target positions needed for the panoramic shot."""
    with np.load(rollout) as a:
        np.testing.assert_allclose(a["ts"], np.arange(526) / 15)
        if str(a["policy"]) != "trained":
            raise ValueError("Expected the saved intermediate policy")
        q, ball = a["q_ts"], a["ball_ts"]
        if q.shape != (526, 16, 6) or ball.shape != (526, 16, 3):
            raise ValueError("Expected 35 seconds in 16 environments")
        data = dict(
            q=q.astype(float).round(6).tolist(),
            ball=ball.astype(float).round(6).tolist(),
        )
    STRIP.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def export_strip():
    data = json.loads(STRIP.read_text())
    q, ball = np.asarray(data["q"]), np.asarray(data["ball"])
    if q.shape != (526, 16, 6) or ball.shape != (526, 16, 3):
        raise ValueError("Invalid intermediate rollout dimensions")
    save("intermediate", dict(body=pcs(q, 0.25, n=10), ball=ball))


def export():
    root = DATA
    export_strip()
    rng = np.random.default_rng(curves.WANDB_SAMPLE_SEED)
    traces = {}
    groups = curves.discover_csv_groups(root / "reward_logs")
    for key in sorted(
        groups,
        key=lambda k: list(curves.COLORS_RL).index(k) if k in curves.COLORS_RL else 999,
    ):
        runs = [curves.load_wandb_style_curve(path, rng) for path in groups[key]]
        ts, mean, std = curves.aggregate_curves(runs, 500)
        if "CPU" in key or "512" in key:
            traces[key] = np.column_stack([ts, mean, std])
    save("learning", traces)
    # The 20 s paper recording is too short for a 10 s camera pass at 5×.
    # Use a continuous rollout from the released policy (see video/README.md).
    with np.load(BUILD / "population_50s.npz") as a:
        np.testing.assert_allclose(a["ts"], np.arange(751) / 15)
        if a["q_ts"].shape != (751, 64, 6) or a["ball_ts"].shape != (751, 64, 3):
            raise ValueError(
                "Expected 50 seconds of robot and target poses at 15 Hz in 64 environments"
            )
        save(
            "population",
            dict(body=pcs(a["q_ts"], 0.25, n=10), ball=a["ball_ts"]),
        )
    replay = root / "traj/video_policy_replays.npz"
    # A missing archive must not silently reuse an older replay.json.
    with np.load(replay) as a:
        save(
            "replay",
            dict(body=pcs(a["q"], 0.25), ball=a["ball"], minutes=a["minutes"]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-intermediate", type=Path)
    args = parser.parse_args()
    if args.archive_intermediate:
        archive_intermediate(args.archive_intermediate)
        export_strip()
    else:
        export()
