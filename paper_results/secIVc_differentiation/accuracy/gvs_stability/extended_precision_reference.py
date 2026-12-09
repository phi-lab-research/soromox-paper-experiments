"""Independent extended-precision complex-step check for fixed zero-order GVS.

Uses direct body-Jacobian quadrature (J.T I J), Taylor matrix exponentials,
and a NumPy extended-precision Cholesky solve. No JAX differentiation or
SoRoMoX dynamics/derivative kernels are used by reference_acceleration.
"""

import argparse
import time
from pathlib import Path
import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=v.dtype)


def ad(v):
    z = np.zeros((3, 3), dtype=v.dtype)
    return np.block([[skew(v[:3]), z], [skew(v[3:]), skew(v[:3])]])


def solve(m, b):
    # Analytic continuation of real SPD Cholesky: plain transpose, no conjugation.
    lower = np.zeros_like(m)
    for i in range(len(b)):
        lower[i, i] = np.sqrt(m[i, i] - lower[i, :i] @ lower[i, :i])
        lower[i + 1 :, i] = (m[i + 1 :, i] - lower[i + 1 :, :i] @ lower[i, :i]) / lower[
            i, i
        ]
    y = np.zeros_like(b)
    x = np.zeros_like(b)
    for i in range(len(b)):
        y[i] = (b[i] - lower[i, :i] @ y[:i]) / lower[i, i]
    for i in range(len(b) - 1, -1, -1):
        x[i] = (y[i] - lower[i + 1 :, i] @ x[i + 1 :]) / lower[i, i]
    return x


def reference_acceleration(data, state, *, series_terms=30):
    n = len(state) // 2
    q, v = state[:n], state[n:]
    dtype = state.dtype
    j = np.zeros((6, n), dtype=dtype)
    vel = np.zeros(6, dtype=dtype)
    bias = vel.copy()
    gravity = data["base_gravity"].astype(dtype)
    mass = np.zeros((n, n), dtype=dtype)
    effort = np.zeros(n, dtype=dtype)
    for ids, h, xi0, basis, inertia in zip(
        data["indices"],
        data["widths"],
        data["reference"],
        data["basis"],
        data["inertias"],
        strict=True,
    ):
        b = h * basis.astype(dtype)
        omega = h * xi0 + b @ q[ids]
        odot = b @ v[ids]
        a = -ad(omega)
        da = -ad(odot)
        power = np.eye(6, dtype=dtype)
        dpower = np.zeros((6, 6), dtype=dtype)
        x = power.copy()
        t = power.copy()
        td = dpower.copy()
        factorial = np.longdouble(1)
        for k in range(1, series_terms + 1):
            dpower = dpower @ a + power @ da
            power = power @ a
            factorial *= k
            x += power / factorial
            t += power / (factorial * (k + 1))
            td += dpower / (factorial * (k + 1))
        s = t @ b
        local_v = s @ v[ids]
        parent_v = x @ vel
        bias = x @ bias + (td @ b) @ v[ids] + ad(parent_v) @ local_v
        vel = parent_v + local_v
        gravity = x @ gravity
        j = x @ j
        j[:, ids] += s
        weighted = inertia.astype(dtype)
        mass += j.T @ (weighted[:, None] * j)
        effort += j.T @ (weighted * (bias - gravity) - ad(vel).T @ (weighted * vel))
    force = data["force"].astype(dtype) + data["force_jac"].astype(dtype) @ (
        state - data["state"].astype(dtype)
    )
    return solve(mass, force - effort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("columns", nargs="*", type=int)
    parser.add_argument("--step", default="1e-20")
    parser.add_argument("--series-terms", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps:
        raise RuntimeError("This check requires extended precision, as on Linux x86_64")
    data = dict(np.load(args.inputs))
    state = data["state"].astype(np.clongdouble)
    step = np.longdouble(args.step)
    if not np.isfinite(step) or step <= 0 or args.series_terms < 1:
        raise ValueError("Step and series term count must be positive")
    columns = args.columns or list(range(state.size))
    if any(c < 0 or c >= state.size for c in columns):
        raise ValueError("Column index outside the state")
    result = {}
    start = time.time()
    acceleration = reference_acceleration(
        data, state, series_terms=args.series_terms
    ).real
    for column in columns:
        perturbed = state.copy()
        perturbed[column] += 1j * step
        result[str(column)] = (
            reference_acceleration(data, perturbed, series_terms=args.series_terms).imag
            / step
        )
        print("column", column, "seconds", time.time() - start, flush=True)
    output = args.output or args.inputs.with_name(args.inputs.stem + "_reference.npz")
    np.savez_compressed(output, acceleration=acceleration, **result)
    print("longdouble epsilon", np.finfo(np.longdouble).eps, flush=True)


if __name__ == "__main__":
    main()
