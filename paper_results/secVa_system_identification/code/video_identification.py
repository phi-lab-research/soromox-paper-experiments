"""Measured and predicted markers on one combined input, with pooled errors."""

from pathlib import Path

import numpy as np

from paper_results.rendering.video_data import BUILD, save


def export():
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "outputs/identification/identification_evaluation.npz") as a:
        rows = []
        for key in ["initial", "identified", "learned"]:
            rmse = np.sqrt(np.mean(np.sum(a[key + "_errors"] ** 2, axis=-1))) * 1e3
            rows.append(
                dict(
                    body=a[key + "_poses"][17, ::4, :3, 3],
                    markers=a[key + "_markers"][17],
                    rmse=float(rmse),
                )
            )
        with np.load(BUILD / "fit.npz") as fit:
            save(
                "identification",
                dict(
                    fit=dict(fit),
                    rows=rows,
                    residual_rmse=float(
                        np.sqrt(
                            np.mean(np.sum(a["fitted_residual_errors"] ** 2, axis=-1))
                        )
                        * 1000
                    ),
                    fit_trace=np.sqrt(
                        np.mean(
                            np.sum(
                                (fit["markers"][100:] - a["measured"][17]) ** 2, axis=-1
                            ),
                            axis=-1,
                        )
                    )
                    * 1000,
                    measured=a["measured"][17],
                    loss=np.load(root / "data/loss_history.npy"),
                ),
            )


if __name__ == "__main__":
    export()
