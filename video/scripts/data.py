"""Run from the repository root. Build the animation inputs from the paper data."""

import sys

import numpy as np

from paper_results.rendering.video_data import BUILD, ROOT, pcs, save


def main():
    for folder in (ROOT / "paper_results").glob("sec*"):
        sys.path.insert(0, str(folder / "code"))
    import video_contact
    import video_control
    import video_cpu
    import video_identification
    import video_learning

    for group in [
        video_contact,
        video_control,
        video_learning,
        video_cpu,
        video_identification,
    ]:
        group.export()
    with np.load(BUILD / "gains.npz") as a:
        save(
            "gain",
            dict(
                body=pcs(a["q"][:, ::2], 0.1),
                steps=a["steps"],
                target=a["target"],
                loss=a["loss"],
            ),
        )
    with np.load(BUILD / "horizon.npz") as a:
        save("horizon", dict(a))


if __name__ == "__main__":
    main()
