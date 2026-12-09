# PCS and GVS spatial-solver validation

The current independent captures use the clean benchmark commits listed in
[the run notes](RESULTS_drl_hpz2.md). PCS and GVS both solve the spatial inertia
equation in ordinary AD and analytical mode. GPU routing remains unchanged.

The reference evaluates all 384 state columns at N=32 using NumPy extended
precision on Linux x86_64 (epsilon 1.0842e-19), Taylor matrix exponentials and
Jacobians, direct quadrature, an independent Cholesky solve, and complex-step
differentiation. Only structural node constants, physical parameters, and
verified affine applied-force coefficients are exported from SoRoMoX.
PCS interval lengths are absorbed into exported integrated twists and bases.
The reference covers the fixed-base, fully active constant-strain benchmark
models. The tolerance is `rtol=1e-7, atol=2e-5`.

| System | Acceleration max error | AD Jacobian max error | Analytical Jacobian max error | Violating Jacobian entries |
| --- | ---: | ---: | ---: | ---: |
| PCS | 2.07e-08 | 4.33e-06 | 4.47e-06 | 0 |
| GVS | 3.36e-09 | 2.5e-06 | 3.03e-06 | 0 |

Changing the complex step from 1e-20 to 1e-14 and Taylor order from 30 to 40
changes the seven checked columns by at most 2.36e-09 (PCS), 2.08e-08 (GVS).

Regression coverage:

- GVS: 33 CPU tests (nine structural/constant-strain checks plus 24 existing
  derivative tests) and nine focused GPU tests pass. Coverage includes scaled
  bases, curved reference strains, higher-order and nonpolynomial exclusions,
  reference-strain parameter directions, full Jacobians, and second derivatives.
- PCS: 40 CPU regression tests (16 PCS plus 24 GVS) pass after sharing the
  factorization algorithm. Three additional routing/physics checks and one
  density-parameter JVP check pass. Six GPU checks pass. Floating bases,
  custom inertias, input derivatives, and unsupported paths remain covered.
- Ruff, formatting, and whitespace checks pass for the source changes.
  GitHub documentation builds pass; CI test jobs are skipped for these drafts.

Current captures, reference inputs, complete reference columns, convergence
checks, comparisons, and test logs are in [accuracy/spatial_solvers](accuracy/spatial_solvers).
The reusable capture/reference/comparison scripts are in `accuracy/gvs_stability`.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/path/to/the-corresponding-soromox-checkout/src
# Choose pcs or gvs and the matching checkout.
python paper_results/secIVc_differentiation/accuracy/gvs_stability/capture_jacobians.py \
  --system pcs --segments 32 --output-prefix /tmp/pcs_capture_32
python paper_results/secIVc_differentiation/accuracy/gvs_stability/extended_precision_reference.py \
  /tmp/pcs_capture_32_reference_inputs.npz
python paper_results/secIVc_differentiation/accuracy/gvs_stability/compare_reference.py \
  /tmp/pcs_capture_32_reference_inputs_reference.npz /tmp/pcs_capture_32.npz \
  --output /tmp/pcs_reference_comparison.json
```
