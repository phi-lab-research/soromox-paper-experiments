"""Use only SoRoSim and SoRoMoX at matching physical times."""

from pathlib import Path

import numpy as np
from cpu_agreement_data import CASES, positions_at

from paper_results.rendering.video_data import save


def export():
    root = Path(__file__).resolve().parents[1] / "data/rollouts"
    data = {}
    for case in CASES:
        data[case] = []
        for backend in ["sorosim", "soromox"]:
            with np.load(root / f"{case}_{backend}.npz") as a:
                data[case].append(positions_at(a, np.linspace(0, 3, 121)))
    save("cpu", data)


if __name__ == "__main__":
    export()
