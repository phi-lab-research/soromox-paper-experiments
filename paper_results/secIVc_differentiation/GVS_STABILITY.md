# GVS spatial-solver validation

The CPU solver in SoRoMoX commit `032bc8657722fbbba8555916426eb00ed4a886e9`
eliminates local segment coordinates from tip to base and recovers accelerations
from base to tip. Local inertia blocks include distributed quadrature inertia
and optional tip inertia. This avoids the global dense mass matrix in forward
dynamics, without regularization or a segment-count threshold.

Both ordinary AD and analytical mode differentiate the same spatial inertia
equation. Ordinary mode differentiates the recursive action with JAX; custom mode
uses analytical inertial derivatives. The GPU route retains its dense solve.
The full clean-commit CPU sweep and paper figure are reported in
[RESULTS_drl_hpz2.md](RESULTS_drl_hpz2.md).

## Independent reference

The reference uses NumPy extended precision on Linux x86_64 (epsilon 1.0842e-19),
Taylor matrix exponentials/Jacobians, direct quadrature `J.T I J`, an independent
Cholesky implementation, and complex-step differentiation. It evaluates all
**384 state columns at N=32** without production dynamics or derivative kernels.
Structural node layout, physical constants, and affine applied-force coefficients
come from the benchmark model. The exporter verifies that affine relation.
This reference covers the fixed-base, zero-order, fully active GVS benchmark.

Changing the complex step from 1e-20 to 1e-14 and Taylor order from 30 to 40 changes
the seven checked columns by at most 2.09e-8. The full comparison uses
**rtol=1e-7, atol=2e-5**.

| Quantity | Maximum absolute error | Violating entries |
| --- | ---: | ---: |
| Acceleration | 3.36e-9 | 0 |
| AD forward Jacobian | 2.51e-6 | 0 |
| AD reverse Jacobian | 2.51e-6 | 0 |
| Analytical forward Jacobian | 3.03e-6 | 0 |
| Analytical reverse Jacobian | 3.03e-6 | 0 |

These captures were made before committing the implementation. Every file in
`accuracy/gvs_stability/articulated/manifest.json` matches source commit `032bc865`
exactly. Capture metadata retains the actual source state at measurement time.
The performance sweep is a separate run on the clean committed checkout.

## Regression coverage

- 24 GVS derivative tests pass, including explicit input Jacobians, passive
  forces, full inertias, floating bases, second derivatives, and the large-model
  independent-reference regression.
- Six motion-reuse and second-derivative checks pass, including rigid and
  floating models. Local motion is prepared once.
- Eleven PCS compatibility tests pass with the shared solver interface.
- Six GPU derivative tests pass. The float32 reference comparison requests
  `jax.default_matmul_precision("highest")`; production GPU settings are unchanged.
- Four heterogeneous-chain checks cover all joint types and variable strain bases
  with 83/89 velocities, fixed/floating bases, and diagonal/full inertias.
  Acceleration recovery errors are below 7e-9.
- A forward-dynamics density-parameter JVP agrees between differentiation modes.
- Lint and whitespace checks pass.

Accepted raw arrays, reference scripts, source manifest, and validation logs are
in [accuracy/gvs_stability](accuracy/gvs_stability). Performance measurements and
source attribution for each plotted point are in the main result datasets.
