"""Export both contact trials against the same scene and time base."""

from pathlib import Path

import numpy as np

from paper_results.rendering.video_data import at, pcs, save


def export():
    root = Path(__file__).resolve().parents[1] / "data"
    data = {}
    for k in ["without", "with"]:
        with np.load(root / f"rollout_{k}_cbf.npz") as a:
            body = pcs(at(a["q_ts"], 241), 0.30)
            target = a["target_center"]
            d = np.linalg.norm(body[:, -1] - target, axis=1)
            np.testing.assert_allclose(d, at(a["distance"], 241), atol=1.0e-7)
            data[k] = dict(
                body=body,
                force=at(a["force"], 601),
                distance=at(a["distance"], 601) * 1000,
            )
            data.update(
                target=target, obstacles=a["obs_centers"], radius=a["obs_radii"]
            )
    save("contact", data)


if __name__ == "__main__":
    export()
