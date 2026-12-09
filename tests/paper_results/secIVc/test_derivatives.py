"""Validate query semantics and prevent misleading benchmark plots."""

import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
CODE = REPO / "paper_results/secIVc_differentiation/code"


def load(name):
    spec = importlib.util.spec_from_file_location(name, CODE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load("generate_derivative_benchmark")
plotter = load("plot_computational_performance")


class LinearSystem:
    def forward_dynamics(self, t, y, actuation_args):
        return jnp.array([y[1], -2 * y[0] - 0.3 * y[1] + actuation_args[0][0]])


def test_five_queries_against_linear_system():
    model = LinearSystem()
    y, u = jnp.array([0.2, -0.3]), jnp.array([0.1])
    d, w = jnp.array([0.6, 0.8]), jnp.array([-0.8, 0.6])
    matrix = np.array([[0.0, 1.0], [-2.0, -0.3]])
    expected = {
        "state_jvp": matrix @ d,
        "state_vjp": matrix.T @ w,
        "state_jacfwd": matrix,
        "state_jacrev": matrix,
    }
    for query in generator.QUERIES:
        fn, inputs = generator.build_query(model, query, y, u, d, w, 3, 0.01)
        output = jax.jit(fn)(*inputs)
        if query != "rollout_gradient":
            np.testing.assert_allclose(output, expected[query], atol=1e-6)
            continue
        # Independent closed-form discrete linear-system sensitivities.
        transition = np.eye(2) + 0.01 * matrix
        control = np.array([0.0, 0.01])
        initial_map = np.linalg.matrix_power(transition, 3)
        control_map = np.stack(
            [np.linalg.matrix_power(transition, 2 - i) @ control for i in range(3)],
            axis=1,
        )
        final = initial_map @ y + control_map @ np.full(3, 0.1)
        np.testing.assert_allclose(output[0], initial_map.T @ final, atol=1e-6)
        np.testing.assert_allclose(output[1][:, 0], control_map.T @ final, atol=1e-6)


def document():
    settings = {k: 1 for k in plotter.PROTOCOL_KEYS}
    settings.update(
        systems=["pcs", "gvs"],
        segment_counts=[1, 2],
        queries=list(generator.QUERIES),
        repeats=2,
    )
    env = {k: "test" for k in plotter.ENVIRONMENT_KEYS}
    env.update(x64_enabled=True, device_id="cpu:test:0")
    rows = []
    for system in settings["systems"]:
        for size in settings["segment_counts"]:
            for query in settings["queries"]:
                rows.append(
                    dict(
                        system=system,
                        segments=size,
                        query=query,
                        num_velocities=6 * size,
                        identity_actuation=True,
                        agreement_passed=True,
                        environment=env.copy(),
                        ad={"median_s": 2.0, "samples_s": [1.0, 3.0]},
                        custom={"median_s": 1.0, "samples_s": [0.5, 1.5]},
                        speedup=2.0,
                    )
                )
    return dict(
        schema_version=1,
        protocol="cpu-identity-full-strain-v1",
        run_id="test-fixture-not-measurements",
        settings=settings,
        failures=[],
        results=rows,
    )


def write(tmp_path, doc):
    path = tmp_path / "data.json"
    path.write_text(json.dumps(doc))
    return path


def test_valid_multisystem_grid(tmp_path):
    rows, _ = plotter.load_measurements(
        [write(tmp_path, document())], ["pcs", "gvs"], generator.QUERIES
    )
    assert len(rows) == 20


@pytest.mark.parametrize(
    "corruption",
    [
        "duplicate",
        "missing",
        "failed",
        "wrong_ratio",
        "nonfinite",
        "reduced_strains",
        "wrong_median",
        "mixed_cpu",
        "mixed_precision",
    ],
)
def test_reject_invalid_comparisons(tmp_path, corruption):
    doc = document()
    if corruption == "duplicate":
        doc["results"].append(doc["results"][0])
    elif corruption == "missing":
        doc["results"].pop()
    elif corruption == "failed":
        doc["failures"].append({"error": "OOM"})
    elif corruption == "wrong_ratio":
        doc["results"][0]["speedup"] = 20
    elif corruption == "nonfinite":
        doc["results"][0]["custom"]["samples_s"] = [float("nan"), 1]
    elif corruption == "reduced_strains":
        doc["results"][0]["num_velocities"] = 2
    elif corruption == "wrong_median":
        doc["results"][0]["custom"]["median_s"] = 0.5
    elif corruption == "mixed_cpu":
        doc["results"][0]["environment"]["cpu_model"] = "different"
    elif corruption == "mixed_precision":
        doc["results"][0]["environment"]["x64_enabled"] = False
    with pytest.raises(ValueError):
        plotter.load_measurements(
            [write(tmp_path, doc)], ["pcs", "gvs"], generator.QUERIES
        )


def test_combined_figure_preserves_gpu_bands_and_labels(tmp_path, monkeypatch):
    import matplotlib.figure

    inspected = []
    original = matplotlib.figure.Figure.savefig

    def check(fig, *args, **kwargs):
        assert len(fig.axes) == 2
        assert fig.axes[0].get_xscale() == "log"
        assert fig.axes[1].get_xscale() == "linear"
        assert fig.axes[1].get_yscale() == "log"
        assert not fig.legends
        from matplotlib.legend import Legend

        legends = [
            [child for child in ax.get_children() if isinstance(child, Legend)]
            for ax in fig.axes
        ]
        assert [len(items) for items in legends] == [2, 2]
        labels = [
            {text.get_text() for legend in items for text in legend.get_texts()}
            for items in legends
        ]
        assert labels[0] == {"Articulated", "Planar PCS", "Spatial PCS", "GVS"} | {
            f"$N={n}$" for n in (1, 2, 4, 8, 16, 32)
        }
        assert labels[1] == set(plotter.QUERY_LABELS.values()) | {"PCS", "GVS"}
        assert len(fig.axes[0].collections) == 4
        assert all(band.get_alpha() == 0.035 for band in fig.axes[0].collections)
        assert all(not ax.get_title() for ax in fig.axes)
        inspected.append(True)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", check)
    output = plotter.compose(
        [write(tmp_path, document())],
        REPO
        / "paper_results/secIVb_parallel_rollouts_gpu/data/parallel_rollout_benchmark.csv",
        tmp_path / "figure",
        ["pcs", "gvs"],
        list(generator.QUERIES),
    )
    assert output.exists() and len(inspected) == 3
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["query_colors"] == plotter.QUERY_COLORS
    assert metadata["dimensions_mm"] == [180, 70]


def test_explicit_failures_require_opt_in_and_exact_coverage(tmp_path):
    doc = document()
    row = doc["results"].pop()
    failure = {k: row[k] for k in ("system", "segments", "query")}
    failure["error"] = "Numerical agreement failed"
    doc["failures"] = [failure]
    path = write(tmp_path, doc)
    with pytest.raises(ValueError, match="failed cases"):
        plotter.load_measurements([path], ["pcs", "gvs"], generator.QUERIES)
    rows, audit = plotter.load_measurements(
        [path], ["pcs", "gvs"], generator.QUERIES, allow_failed_cases=True
    )
    assert len(rows) == 19 and len(audit["failed_cases"]) == 1
    doc["results"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        plotter.load_measurements(
            [write(tmp_path, doc)], ["pcs", "gvs"], generator.QUERIES, True
        )
    doc["results"].append(row)
    with pytest.raises(ValueError, match="Duplicate"):
        plotter.load_measurements(
            [write(tmp_path, doc)], ["pcs", "gvs"], generator.QUERIES, True
        )


def test_failed_measurement_breaks_curve_and_adds_notice(tmp_path, monkeypatch):
    import matplotlib.figure

    doc = document()
    doc["settings"]["segment_counts"] = [1, 2, 3]
    third = [
        dict(r, segments=3, num_velocities=18)
        for r in doc["results"]
        if r["segments"] == 1
    ]
    doc["results"].extend(third)
    failed = next(
        r
        for r in doc["results"]
        if (r["system"], r["segments"], r["query"]) == ("gvs", 2, "state_jacfwd")
    )
    doc["results"].remove(failed)
    doc["failures"] = [
        {k: failed[k] for k in ("system", "segments", "query")}
        | {"error": "Numerical agreement failed"}
    ]
    inspected = []

    def check(fig, *args, **kwargs):
        curve = fig.axes[1].lines[7]  # GVS forward Jacobian.
        np.testing.assert_array_equal(curve.get_xdata(), [1, 2, 3])
        np.testing.assert_allclose(curve.get_ydata(), [2, np.nan, 2], equal_nan=True)
        assert any("1 failed comparisons omitted" in t.get_text() for t in fig.texts)
        inspected.append(True)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", check)
    monkeypatch.setattr(plotter, "sha256", lambda path: "test")
    # Supply an empty SVG because compose normalizes its trailing whitespace.
    output = tmp_path / "figure"
    output.mkdir()
    (output / "computational_performance.svg").write_text("")
    plotter.compose(
        [write(tmp_path, doc)],
        REPO
        / "paper_results/secIVb_parallel_rollouts_gpu/data/parallel_rollout_benchmark.csv",
        output,
        ["pcs", "gvs"],
        list(generator.QUERIES),
        True,
        True,
    )
    assert len(inspected) == 3


def test_per_system_cpu_affinity_is_recorded_and_consistent(tmp_path):
    doc = document()
    for row in doc["results"]:
        row["environment"]["cpu_affinity"] = [7 if row["system"] == "pcs" else 6]
    rows, audit = plotter.load_measurements(
        [write(tmp_path, doc)], ["pcs", "gvs"], generator.QUERIES
    )
    assert len(rows) == 20
    assert audit["cpu_affinity_by_system"] == {"pcs": [7], "gvs": [6]}
    doc["results"][0]["environment"]["cpu_affinity"] = [3]
    with pytest.raises(ValueError, match="Mixed CPU affinity within a system"):
        plotter.load_measurements(
            [write(tmp_path, doc)], ["pcs", "gvs"], generator.QUERIES
        )
