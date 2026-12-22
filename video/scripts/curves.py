"""Compact plot inputs for the browser, derived from the exported simulations."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((HERE / "build" / f"{name}.json").read_text())


def motion_samples(gain):
    """Short, synchronized excerpts for the two animated diagrams."""
    # The gain exporter samples at 50 Hz. Show 0 to 300 ms after one update.
    sample = gain["steps"].index(1)
    body = np.array(gain["body"][sample][:16])
    target = np.array(gain["target"])
    population = read("population")
    # Four simultaneous environments, from reset through 60 control actions.
    ids = [0, 11, 15, 30]
    arms = np.array(population["body"][:61])[:, ids]
    targets = np.array(population["ball"][:61])[:, ids]
    with np.load(HERE / "build/population_50s.npz") as a:
        rewards = a["rewards"][:60, ids]
        np.testing.assert_allclose(a["ball_ts"][:61, ids], targets, atol=1e-7)
    # Action i yields the reward for the resulting pose i + 1.
    distance = np.linalg.norm(arms[1:, :, -1] - targets[1:], axis=2)
    np.testing.assert_array_equal(distance < 0.01, rewards > 0)

    def mm(points):
        return (points * 1000).round(2).tolist()

    return dict(
        gain=dict(body=mm(body), target=mm(target)),
        rollouts=[
            dict(
                body=mm(arms[:, i]),
                target=mm(targets[:, i]),
                reward=rewards[:, i].round(4).tolist(),
            )
            for i in range(len(ids))
        ],
    )


def export():
    folder = HERE.parent / "paper_results" / "secIVb_parallel_rollouts_gpu" / "data"
    with (folder / "parallel_rollout_benchmark.csv").open() as f:
        rates = {
            int(row["batch_size"]): float(row["total_speed_ratio"])
            for row in csv.DictReader(f)
            if row["system"] == "gvs" and row["segment_count"] == "1"
        }
    differentiation = HERE.parent / "paper_results" / "secIVc_differentiation" / "data"
    reverse = {}
    for system in ("pcs", "gvs"):
        with (differentiation / f"{system}_cpu_drl_hpz2_spatial.csv").open() as f:
            rows = list(csv.DictReader(f))
        reverse[system] = {
            name: max(float(row["speedup"]) for row in rows if row["query"] == name)
            for name in ("rollout_gradient", "state_jacrev")
        }
    contact = read("contact")
    gain = read("gain")
    (HERE / "assets/motion.json").write_text(
        json.dumps(motion_samples(gain), separators=(",", ":"), allow_nan=False) + "\n"
    )
    marker = read("identification")
    minutes = read("replay")["minutes"]
    obj = dict(
        minutes=minutes,
        reverse=reverse,
        contact={
            k: {s: contact[k][s] for s in ["force", "distance"]}
            for k in ["with", "without"]
        },
        gain={k: gain[k] for k in ["steps", "loss"]},
        ky=read("control")["ky"],
        rmse=[round(row["rmse"], 1) for row in marker["rows"]],
        identify=marker["loss"],
        fit_trace=marker["fit_trace"],
        fitted=marker["residual_rmse"],
        throughput=[round(rates[2**j] / rates[1], 1) for j in range(11)],
        learning=read("learning"),
    )
    (HERE / "assets/curves.json").write_text(
        json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    export()
