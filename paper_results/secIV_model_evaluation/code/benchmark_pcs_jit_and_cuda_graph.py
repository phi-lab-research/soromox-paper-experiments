"""Paired steady-state latency of one spatial PCS dynamics query, in microseconds."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

# Keep JAX on the CPU. The Warp measurement owns its CUDA context and buffers.
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import numpy as np
from soromox.systems import PCS, LinkSpec


def measure(baseline, optimized, repetitions, calls):
    """Both functions return only after execution completes."""
    for _ in range(5):
        baseline()
        optimized()
    samples = [[], []]
    for i in range(repetitions):
        for index in (i % 2, 1 - i % 2):
            query = (baseline, optimized)[index]
            start = perf_counter_ns()
            for _ in range(calls):
                query()
            samples[index].append((perf_counter_ns() - start) / (1000 * calls))
    a, b = np.median(samples, axis=1)
    return dict(
        baseline_us=samples[0],
        optimized_us=samples[1],
        median_us=[a, b],
        speedup=a / b,
        calls_per_sample=calls,
    )


def check(values, reference):
    for a, b in zip(values, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-9, equal_nan=False)
    return max(
        float(np.max(np.abs(a - b))) for a, b in zip(values, reference, strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=101)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    link = LinkSpec.circular(
        length=0.15,
        radius=0.01,
        density=1000.0,
        young_modulus=1e6,
        shear_modulus=1e5,
        material_damping_coefficient=362.0,
        reference_strain=jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
    )
    robot = PCS.from_links([link, link])
    q = jnp.array([0.1, 1.5, 0.4, 0.01, 0.0, 0.0, -0.2, -1.0, 0.9, 0.0, 0.0, 0.01])
    v = jnp.linspace(-0.2, 0.3, q.size)

    def evaluate(q, v):
        return robot.dynamics_terms(q, v, backend="jax")

    compiled = jax.jit(evaluate)
    reference = tuple(map(np.asarray, evaluate(q, v)))
    jit_error = check(compiled(q, v), reference)
    cpu = measure(
        lambda: jax.block_until_ready(evaluate(q, v)),
        lambda: jax.block_until_ready(compiled(q, v)),
        args.repetitions,
        10,
    )
    cpu["max_abs_error"] = jit_error
    print("CPU", cpu["median_us"], cpu["speedup"], flush=True)

    import warp as wp
    from soromox.execution.warp.pcs.prepared_launches import dynamics

    device = wp.get_device("cuda:0")
    with wp.ScopedDevice(device):
        launch = dynamics(robot, 1, device)
        states = [wp.array(np.asarray(a)[None, :], dtype=wp.float64) for a in (q, v)]
        outputs = [wp.empty((1, *a.shape), dtype=wp.float64) for a in reference]

        def direct():
            launch(*states, outputs)
            wp.synchronize_stream()

        direct()
        expected = [a.numpy()[0].copy() for a in outputs]
        cross_error = check(expected, reference)
        with wp.ScopedCapture() as capture:
            launch(*states, outputs)

        def replay():
            wp.capture_launch(capture.graph)
            wp.synchronize_stream()

        for a in outputs:
            a.fill_(float("nan"))
        replay()
        graph_error = check([a.numpy()[0] for a in outputs], expected)
        gpu = measure(direct, replay, args.repetitions, 200)
        gpu.update(max_abs_error=graph_error, max_abs_error_vs_jax=cross_error)
        print("GPU", gpu["median_us"], gpu["speedup"])
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    result = dict(
        cpu=model,
        gpu=device.name,
        precision="float64",
        segments=2,
        query="PCS.dynamics_terms",
        versions={k: version(k) for k in ["soromox", "jax", "jaxlib", "warp-lang"]},
        jit=cpu,
        capture=gpu,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
