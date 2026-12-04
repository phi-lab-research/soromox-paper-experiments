"""Equal-time backbone comparison and motion-based snapshot selection."""

import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from rollout_data import load_rollout, CASES as CASES

CASE = Path(__file__).resolve().parents[1]
PAPER = CASE.parent
sys.path.insert(0, str(PAPER))
from paper_style import PAPER_COLORS

REFERENCE = "soromox"
BACKENDS = ("pyelastica", "sorosim", "soromox")
BASELINES = tuple(b for b in BACKENDS if b != REFERENCE)
LABELS = ("PyElastica", "SoRoSim", "SoRoMoX")
TITLES = ("Planar PCS", "Spatial PCS", "Complex GVS", "Tendon-driven GVS")
COLORS = (PAPER_COLORS["x_t"], PAPER_COLORS["pre_opt_1"], PAPER_COLORS["post_opt_1"])
STYLES = ("--", "-.", "-")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positions_at(run, times):
    times = np.asarray(times)
    source_t = run["t_ts"]
    if times.min() < source_t[0] - 1e-9 or times.max() > source_t[-1] + 1e-9:
        raise ValueError("Cannot extrapolate a rollout")
    flat = run["p_ts"].reshape(len(source_t), -1)
    return np.stack([np.interp(times, source_t, x) for x in flat.T], axis=1).reshape(
        len(times), -1, 3
    )


def common_times(runs):
    """Intersect recorded timestamps at microsecond precision without phase shifts."""
    ticks = [np.rint(run["t_ts"] * 1e6).astype(np.int64) for run in runs.values()]
    common = ticks[0]
    for other in ticks[1:]:
        common = np.intersect1d(common, other)
    if len(common) < 2:
        raise ValueError("Rollouts have fewer than two common recorded timestamps")
    return common / 1e6


def backbone_rms(delta):
    """RMS Euclidean distance across saved backbone points, in metres."""
    return np.sqrt(np.mean(np.sum(np.asarray(delta) ** 2, axis=-1), axis=-1))


def load_comparison(data_dir, case):
    paths = {b: Path(data_dir) / f"{case}_{b}.npz" for b in BACKENDS}
    runs = {b: load_rollout(p) for b, p in paths.items()}
    s = runs["soromox"]["s_ps"]
    if len(s) != 21 or not np.allclose(s, np.linspace(s[0], s[-1], 21)):
        raise ValueError("Expected 21 equally spaced reference-arc-length points")
    for backend, run in runs.items():
        if run["metadata"]["case"] != case or run["metadata"]["backend"] != backend:
            raise ValueError("Archive case/backend does not match its filename")
        np.testing.assert_allclose(run["s_ps"], s, atol=1e-12)
        if run["metadata"]["position_frame"] != "world":
            raise ValueError("Expected world-coordinate backbones")
    t = common_times(runs)
    points = {b: positions_at(run, t) for b, run in runs.items()}
    errors = {b: 1000 * backbone_rms(points[REFERENCE] - points[b]) for b in BASELINES}
    motion = np.linalg.norm(points["soromox"][:, -1] - points["soromox"][0, -1], axis=1)
    peaks, _ = find_peaks(motion, prominence=0.01)
    first_peak = int(peaks[0]) if len(peaks) else int(np.argmax(motion))
    peak_time = t[first_peak]
    # Onset, first deformation maximum, and a late state. No baseline errors enter selection.
    desired = (0.5 * peak_time, peak_time, 2.8)
    indices = [int(np.argmin(abs(t - v))) for v in desired]
    return dict(
        case=case,
        t=t,
        s=s,
        points=points,
        errors=errors,
        snapshot_indices=indices,
        source_sha256={p.name: sha256(p) for p in paths.values()},
    )


def normalized_backbone_rmse(delta, arc_lengths):
    """Mean temporal point RMSE / reference arc length, as a percentage.

    The fixed base (s=0) is excluded from the percentage average.
    This is an arithmetic mean of pointwise normalized RMSE values.
    """
    delta, arc_lengths = np.asarray(delta), np.asarray(arc_lengths)
    if delta.ndim != 3 or delta.shape[1:] != (len(arc_lengths), 3):
        raise ValueError("Expected displacements with shape (time, arc length, 3)")
    positive = arc_lengths > 0
    if not np.any(positive):
        raise ValueError("Need at least one positive reference arc length")
    point_rmse = np.sqrt(np.mean(np.sum(delta[:, positive] ** 2, axis=-1), axis=0))
    return float(100 * np.mean(point_rmse / arc_lengths[positive]))


def metrics(comparison):
    t = comparison["t"]
    result = {}
    for backend, error in comparison["errors"].items():
        result[backend] = {
            name: float(np.sqrt(np.mean(error[mask] ** 2)))
            for name, mask in (
                ("full_rmse_mm", np.ones(len(t), bool)),
                ("early_window_rmse_mm", t <= 2),
                ("late_window_rmse_mm", t > 2),
            )
        }
        result[backend]["mean_pointwise_normalized_rmse_percent"] = (
            normalized_backbone_rmse(
                comparison["points"][REFERENCE] - comparison["points"][backend],
                comparison["s"],
            )
        )
    return result
