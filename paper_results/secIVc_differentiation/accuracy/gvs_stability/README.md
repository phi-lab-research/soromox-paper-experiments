# GVS accuracy evidence

See [the validation notes](../../GVS_STABILITY.md) for results and scope.

- `32_reference_inputs.npz`: physical node constants, state, and affine force
  coefficients for the 32-segment benchmark model.
- `32_reference_inputs_reference.npz`: independent extended-precision complex-step
  reference for all 384 state columns. Outputs are acceleration derivatives;
  the configuration-derivative block is the exact identity for this model.
- `reference-convergence.npz`: seven columns recomputed with step 1e-14 and 40
  Taylor terms, versus 1e-20 and 30 terms in the full reference.
- `articulated/articulated_v2_capture_32.*`: accepted solver's public-API capture
  and actual source metadata at validation time.
- `articulated/articulated_v2_reference_comparison.json`: full reference comparison.
- `articulated/manifest.json`: file hashes matching committed source `032bc865`.
- `articulated/*.log`: passing CPU, GPU, PCS, heterogeneous-layout and parameter
  derivative checks. Validation preceded the commit; the numerical implementation
  is identical to the committed solver.

The NumPy reference needs genuine extended precision, as provided by Linux
x86_64. Its mechanics and derivative calculations are independent of production
kernels. Structural layout, physical constants, and affine applied forces are
exported by `capture_jacobians.py`. This reference covers the fixed-base, fully
active, zero-order benchmark model.

From the experiments root:

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/path/to/soromox-at-032bc865/src
python paper_results/secIVc_differentiation/accuracy/gvs_stability/capture_jacobians.py \
  --segments 32 --output-prefix /tmp/gvs_capture_32
python paper_results/secIVc_differentiation/accuracy/gvs_stability/extended_precision_reference.py \
  /tmp/gvs_capture_32_reference_inputs.npz
python paper_results/secIVc_differentiation/accuracy/gvs_stability/compare_reference.py \
  /tmp/gvs_capture_32_reference_inputs_reference.npz /tmp/gvs_capture_32.npz \
  --output /tmp/reference_comparison.json
```

For the convergence check, add `0 8 14 37 61 82 88 --step 1e-14
--series-terms 40 --output /tmp/convergence.npz` to the reference command.
