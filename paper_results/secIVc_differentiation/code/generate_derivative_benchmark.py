"""Benchmark CPU dynamics derivatives with ordinary AD and optional custom rules.

Each system/size/query pair runs in a fresh process. The parent checkpoints
successful pairs and failures after every case; any failure makes the run fail.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

PAPER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PAPER))
QUERIES = ("state_jvp", "state_vjp", "state_jacfwd", "state_jacrev", "rollout_gradient")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--systems", nargs="+", default=["pcs"])
    p.add_argument(
        "--segment-counts", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32]
    )
    p.add_argument("--queries", nargs="+", choices=QUERIES, default=list(QUERIES))
    p.add_argument("--gauss-points", type=int, default=5)
    p.add_argument("--rollout-steps", type=int, default=8)
    p.add_argument("--rollout-dt", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--state-noise", type=float, default=1e-3)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--calls-per-sample", type=int, default=5)
    p.add_argument("--rtol", type=float, default=1e-7)
    p.add_argument("--atol", type=float, default=1e-8)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument(
        "--output",
        type=Path,
        default=PAPER / "secIVc_differentiation/data/cpu_derivatives.json",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--worker", nargs=3, metavar=("SYSTEM", "SIZE", "QUERY"), help=argparse.SUPPRESS
    )
    p.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    return p


def build_query(model, query, y, u, direction, cotangent, steps, dt):
    """Use dynamic array inputs; parameters stay fixed in all five queries."""
    import jax
    import jax.numpy as jnp

    def dynamics(state, control):
        return model.forward_dynamics(0.0, state, (control,))

    if query == "state_jvp":
        return lambda state, control, d: jax.jvp(
            lambda s: dynamics(s, control), (state,), (d,)
        )[1], (y, u, direction)
    if query == "state_vjp":
        return lambda state, control, w: jax.vjp(lambda s: dynamics(s, control), state)[
            1
        ](w)[0], (y, u, cotangent)
    if query in ("state_jacfwd", "state_jacrev"):
        transform = jax.jacfwd if query == "state_jacfwd" else jax.jacrev
        return transform(dynamics, argnums=0), (y, u)
    if query != "rollout_gradient":
        raise ValueError(query)

    def loss(initial, controls):
        def step(state, control):
            # Explicit Euler is common to every supported fixed-base system.
            return state + dt * dynamics(state, control), None

        final, _ = jax.lax.scan(step, initial, controls)
        return jnp.mean(final**2)

    return jax.grad(loss, argnums=(0, 1)), (y, jnp.broadcast_to(u, (steps, u.size)))


def source_metadata():
    import soromox

    source = Path(soromox.__file__).resolve()
    root = next((p for p in source.parents if (p / ".git").exists()), None)
    info = {"soromox_source_revision": None, "soromox_source_dirty": None}
    if root:

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True
            ).strip()

        info.update(
            soromox_source_revision=git("rev-parse", "HEAD"),
            soromox_source_dirty=bool(git("status", "--porcelain")),
        )
    info["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info["factory_sha256"] = hashlib.sha256(
        (PAPER / "benchmark_common.py").read_bytes()
    ).hexdigest()
    info["cpu_model"] = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        info["cpu_model"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif Path("/proc/cpuinfo").exists():
        info["cpu_model"] = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            info["cpu_model"],
        )
    info["cpu_affinity"] = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    return info


def run_case(args, system, size, query):
    # Set the platform before importing JAX: never silently benchmark a GPU.
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import numpy as np
    from soromox import custom_jvp_mode
    from benchmark_common import (
        benchmark_environment_metadata,
        block_until_ready,
        build_system_with_gauss_points,
        get_system_registry,
    )

    jax.config.update("jax_enable_x64", True)
    config = get_system_registry()[system]
    if config.supports_gauss_points and args.gauss_points < config.min_gauss_points:
        raise ValueError(
            f"{system} requires at least {config.min_gauss_points} Gauss points"
        )
    model = build_system_with_gauss_points(
        config,
        size,
        args.gauss_points if config.supports_gauss_points else None,
        backend="jax",
    )
    expected = {"pcs": 6, "planar_pcs": 3, "gvs": 6}
    if system in expected and (
        model.num_coordinates != expected[system] * size
        or model.num_velocities != expected[system] * size
    ):
        raise ValueError(
            "Expected every strain component active in every segment (GVS order zero)"
        )
    keys = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    q = args.state_noise * jax.random.normal(keys[0], (model.num_coordinates,))
    v = args.state_noise * jax.random.normal(keys[1], (model.num_velocities,))
    y = model.pack_state(q, v)
    u = jnp.zeros(model.num_actuators)
    np.testing.assert_allclose(
        model.actuation_matrix(q),
        np.eye(model.num_velocities),
        rtol=0,
        atol=0,
        err_msg="Benchmark requires identity actuation",
    )
    direction = jax.random.normal(keys[2], y.shape)
    direction /= jnp.linalg.norm(direction)
    cotangent = jax.random.normal(keys[3], y.shape)
    cotangent /= jnp.linalg.norm(cotangent)
    executables, outputs, stats = {}, {}, {}
    for mode in ("ad", "custom"):
        with custom_jvp_mode(mode == "custom"):
            # Fresh closures prevent JAX trace-cache reuse across modes.
            function, inputs = build_query(
                model,
                query,
                y,
                u,
                direction,
                cotangent,
                args.rollout_steps,
                args.rollout_dt,
            )
            block_until_ready(inputs)
            start = time.perf_counter()
            executable = jax.jit(function).lower(*inputs).compile()
            compile_s = time.perf_counter() - start
            output = executable(*inputs)
            block_until_ready(output)
            for _ in range(args.warmups):
                block_until_ready(executable(*inputs))
        executables[mode] = (executable, inputs)
        outputs[mode] = output
        memory = executable.memory_analysis()
        stats[mode] = {
            "compile_s": compile_s,
            "samples_s": [],
            "compiler_temp_bytes": getattr(memory, "temp_size_in_bytes", None),
        }
    refs, structure = jax.tree.flatten(outputs["ad"])
    candidates, other = jax.tree.flatten(outputs["custom"])
    if structure != other:
        raise ValueError("Derivative output structures differ")
    max_abs, max_scaled = 0.0, 0.0
    for ref, candidate in zip(refs, candidates, strict=True):
        ref, candidate = np.asarray(ref), np.asarray(candidate)
        if not np.isfinite(ref).all() or not np.isfinite(candidate).all():
            raise ValueError("Nonfinite derivative")
        np.testing.assert_allclose(candidate, ref, rtol=args.rtol, atol=args.atol)
        diff = float(np.max(np.abs(candidate - ref)))
        max_abs = max(max_abs, diff)
        max_scaled = max(
            max_scaled, diff / max(float(np.max(np.abs(ref))), args.atol, 1e-30)
        )
    for repeat in range(args.repeats):
        for mode in ("ad", "custom") if repeat % 2 == 0 else ("custom", "ad"):
            executable, inputs = executables[mode]
            start = time.perf_counter()
            for _ in range(args.calls_per_sample):
                block_until_ready(executable(*inputs))
            stats[mode]["samples_s"].append(
                (time.perf_counter() - start) / args.calls_per_sample
            )
    for values in stats.values():
        values["median_s"] = float(np.median(values["samples_s"]))
    return {
        "system": system,
        "segments": size,
        "size_label": config.size_label,
        "query": query,
        "num_coordinates": model.num_coordinates,
        "num_velocities": model.num_velocities,
        "num_actuators": model.num_actuators,
        "identity_actuation": True,
        "agreement_passed": True,
        "max_abs_difference": max_abs,
        "max_scaled_difference": max_scaled,
        "ad": stats["ad"],
        "custom": stats["custom"],
        "speedup": stats["ad"]["median_s"] / stats["custom"]["median_s"],
        "environment": benchmark_environment_metadata(jax.devices("cpu")[0])
        | source_metadata(),
    }


def write_results(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(document, indent=2) + "\n")
    temp.replace(path)
    fields = [
        "system",
        "segments",
        "query",
        "num_velocities",
        "ad_median_s",
        "custom_median_s",
        "speedup",
        "max_abs_difference",
    ]
    with path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in document["results"]:
            writer.writerow(
                {k: row[k] for k in fields if k in row}
                | {
                    "ad_median_s": row["ad"]["median_s"],
                    "custom_median_s": row["custom"]["median_s"],
                }
            )


def main(argv=None):
    import math

    args = parser().parse_args(argv)
    for name in ("gauss_points", "rollout_steps", "repeats", "calls_per_sample"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.warmups < 0 or not args.segment_counts or min(args.segment_counts) < 1:
        raise ValueError("Warmups must be nonnegative and segment counts positive")
    for name in ("rollout_dt", "timeout", "state_noise", "rtol", "atol"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if args.worker:
        system, size, query = args.worker
        result = run_case(args, system, int(size), query)
        args.worker_output.write_text(json.dumps(result))
        return 0
    os.environ["JAX_PLATFORMS"] = "cpu"
    from benchmark_common import get_system_registry, normalize_system_names

    args.systems = normalize_system_names(args.systems, get_system_registry())
    if args.output.suffix != ".json":
        raise ValueError("--output must end in .json")
    if not args.force and any(
        p.exists() for p in (args.output, args.output.with_suffix(".csv"))
    ):
        raise FileExistsError("Output exists; pass --force or choose a new path")
    settings = {
        k: v
        for k, v in vars(args).items()
        if k not in ("output", "force", "worker", "worker_output")
    }
    document = {
        "schema_version": 1,
        "run_id": str(uuid.uuid4()),
        "protocol": "cpu-identity-full-strain-v1",
        "settings": settings,
        "results": [],
        "failures": [],
    }
    write_results(args.output, document)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="soromox-derivatives-") as tmp:
        result_path = Path(tmp) / "result.json"
        for system in args.systems:
            for size in sorted(set(args.segment_counts)):
                for query in dict.fromkeys(args.queries):
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        system,
                        str(size),
                        query,
                        "--worker-output",
                        str(result_path),
                    ]
                    for name in (
                        "gauss_points",
                        "rollout_steps",
                        "rollout_dt",
                        "seed",
                        "state_noise",
                        "warmups",
                        "repeats",
                        "calls_per_sample",
                        "rtol",
                        "atol",
                    ):
                        command += [
                            "--" + name.replace("_", "-"),
                            str(getattr(args, name)),
                        ]
                    print(f"{system} N={size} {query}", flush=True)
                    try:
                        result = subprocess.run(
                            command,
                            capture_output=True,
                            text=True,
                            timeout=args.timeout,
                        )
                        if result.returncode:
                            raise RuntimeError(result.stderr[-12000:])
                        document["results"].append(json.loads(result_path.read_text()))
                    except (
                        subprocess.TimeoutExpired,
                        RuntimeError,
                        json.JSONDecodeError,
                    ) as exc:
                        document["failures"].append(
                            {
                                "system": system,
                                "segments": size,
                                "query": query,
                                "error": str(exc),
                            }
                        )
                        print(f"FAILED: {exc}", file=sys.stderr, flush=True)
                    write_results(args.output, document)
    return int(bool(document["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
