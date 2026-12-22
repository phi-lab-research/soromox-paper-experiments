"""Compact plot inputs for the browser, derived from the exported simulations."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((HERE / "build" / f"{name}.json").read_text())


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
