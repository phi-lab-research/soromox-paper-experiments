# PCS and GVS spatial-solver validation

Both fresh N=32 captures use clean SoRoMoX main `42bd17efa1105931185e4f383e0a67d4d15beec2`, matching
the complete CPU timing sweeps. Both modes use spatial block elimination.
The reference covers the fixed-base, fully active constant-strain benchmark
models at `rtol=1e-7, atol=2e-5`.

The independent reference evaluates all 384 state columns using NumPy extended
precision on Linux x86_64 (epsilon 1.0842e-19), Taylor matrix exponentials and
Jacobians, direct quadrature, an independent Cholesky solve, and complex-step
differentiation. Only structural node constants, physical parameters, and
verified affine applied-force coefficients are exported from SoRoMoX.
PCS interval lengths are absorbed into exported integrated twists and bases.

| System | Acceleration max error | AD Jacobian max error | Analytical Jacobian max error | Violating Jacobian entries |
| --- | ---: | ---: | ---: | ---: |
| PCS | 2.07e-08 | 4.33e-06 | 4.47e-06 | 0 |
| GVS | 3.36e-09 | 2.5e-06 | 3.03e-06 | 0 |

Both `jacfwd` and `jacrev` pass in ordinary AD and analytical mode. All capture
arrays are finite, and both primal accelerations pass the reference tolerance,
as recorded in `primal_checks.json`. The stored reference and convergence
arrays were reused for both systems after every exported state and physical
input array matched the previous reference inputs exactly. New SoRoMoX values
and Jacobians were computed for this revision.
`reference_provenance.json` records the equality checks, input hashes, reference
hashes, and capture/reference script hashes.

Changing the complex step from 1e-20 to 1e-14 and Taylor order from 30 to 40
changes the seven checked columns by at most 2.36e-09 (PCS) and 2.08e-08 (GVS).

All 27 CPU inertia-solver selection tests pass on the same source revision.
They cover PCS/GVS, solver choices, both derivative modes, explicit Jacobians,
parameter fallbacks, floating bases, unsupported layouts, and backend errors.
The log is included alongside the fresh captures.

Current captures, reference inputs, complete reference columns, convergence
checks, comparisons, and provenance are in
[accuracy/spatial_solvers](accuracy/spatial_solvers). Reusable scripts are in
`accuracy/gvs_stability`.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/path/to/soromox/src
# Choose pcs or gvs.
python paper_results/secIVc_differentiation/accuracy/gvs_stability/capture_jacobians.py \
  --system pcs --segments 32 --output-prefix /tmp/pcs_capture_32
python paper_results/secIVc_differentiation/accuracy/gvs_stability/extended_precision_reference.py \
  /tmp/pcs_capture_32_reference_inputs.npz
python paper_results/secIVc_differentiation/accuracy/gvs_stability/compare_reference.py \
  /tmp/pcs_capture_32_reference_inputs_reference.npz /tmp/pcs_capture_32.npz \
  --output /tmp/pcs_reference_comparison.json
```
