# PCS and GVS CPU derivatives on drl-hpz2

All **130 plotted comparisons pass**: 65 newly measured GVS cases and 65 retained
PCS cases. The GVS sweep uses the spatial block-elimination solver in
[SoRoMoX PR #276](https://github.com/phi-lab-research/soromox/pull/276), clean source
`032bc8657722fbbba8555916426eb00ed4a886e9`. The benchmark exited with status **0**.
The figure is generated with strict validation, without `--allow-failed-cases`.

## Source and measurement protocol

- GVS: new full sweep at `032bc865`, all five queries and all 13 sizes.
- PCS: measurements at `a7ff601a86909740119eb9f82031394fe2b0f232`, retained verbatim
  from the passing PCS measurements. The derived PCS JSON records the original
  file hash and selection operation. These rows were not rerun or relabeled.
  PCS retains its existing inertia solver; 11 compatibility tests pass after the
  shared solver-interface change.
- N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32.
- Intel Core Ultra 9 285K on drl-hpz2, CPU core 3, Python 3.12.13,
  JAX/JAXlib 0.11.0, FP64. The workstation was not exclusively reserved.
- All six strains active in every segment, identity actuation, five Gauss points.
  GVS uses fixed joints and a zero-order Legendre basis. Factories preserve the
  different physical models: PCS length 0.1 m per segment, GVS 0.25 m. Total length
  grows with N. Ratios compare AD and custom mode within each model, rather than
  identical-robot PCS/GVS runtimes.
- Three warmups, ten alternating blocks of five synchronized calls per mode.
  Compilation is excluded and recorded separately. Raw samples are not filtered.
- Seed zero; state perturbation standard deviation 1e-3. Rollout loss is mean
  squared final state after eight explicit Euler steps of 1e-4 s, differentiated
  with respect to initial state and controls. Physical parameters stay fixed.
- Identical generator/factory hashes across the two input datasets. The remote
  experiments checkout is `bd11cd73e073ed4e7264033ecd4b95f52ef3334f`; the two scripts
  match this PR byte for byte. Each row records the actual loaded source,
  runtime versions, CPU affinity, and hashes. Installed version strings alone
  do not identify the implementation.

## Numerical validation

The criterion remains **rtol=1e-7, atol=2e-5**. All 65 new GVS cases pass,
including forward and reverse full Jacobians at every measured size.
Both ordinary AD and analytical mode use the spatial solver; ordinary AD still
uses JAX differentiation of the inertia action. No residual corrections,
regularization, segment-count thresholds, or tolerance relaxation are used.

The [independent accuracy investigation](GVS_STABILITY.md) evaluates all 384 state
columns at N=32 using extended precision and complex-step differentiation.
Maximum Jacobian errors are about 3e-6, with zero violating entries.
Those reference captures and broader tests used the pre-commit snapshot; every
file in its manifest matches the committed source exactly. The benchmark here
is a separate measurement on the clean commit. Direct AD/custom agreement alone
is not treated as an independent accuracy reference.

Maximum PCS AD/custom absolute difference in the plotted dataset: **1.14706e-05**.

Maximum GVS AD/custom absolute difference in the plotted dataset: **3.08933e-06**.

## Speedups

Speedup is median AD runtime divided by median analytical-mode runtime for the
same query and differentiation direction. The new solver accelerates ordinary
AD as well as analytical mode; old and new AD baselines are not mixed.
Connecting lines are visual guides, and measurements can vary with host load.

### PCS (retained)

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.48x | 0.92x | 0.73x | 1.10x | 1.50x |
| 2 | 0.95x | 1.18x | 1.70x | 2.38x | 1.54x |
| 4 | 0.99x | 1.25x | 3.56x | 6.64x | 1.59x |
| 6 | 1.07x | 1.38x | 7.58x | 26.04x | 1.76x |
| 8 | 1.16x | 1.52x | 25.67x | 46.48x | 2.01x |
| 10 | 1.25x | 1.68x | 37.21x | 52.75x | 2.28x |
| 12 | 1.33x | 1.86x | 48.81x | 64.86x | 3.02x |
| 14 | 1.46x | 2.82x | 50.24x | 80.39x | 3.01x |
| 16 | 1.57x | 2.47x | 42.22x | 81.17x | 3.24x |
| 20 | 1.73x | 5.13x | 70.40x | 96.89x | 5.96x |
| 24 | 1.92x | 3.95x | 72.87x | 109.21x | 7.01x |
| 28 | 2.11x | 13.57x | 77.52x | 104.98x | 8.35x |
| 32 | 2.31x | 15.77x | 60.84x | 122.20x | 9.64x |

### GVS (new spatial solver)

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.19x | 1.24x | 1.58x | 1.55x | 1.27x |
| 2 | 1.17x | 1.23x | 2.49x | 2.07x | 1.20x |
| 4 | 1.23x | 1.22x | 4.54x | 7.14x | 1.15x |
| 6 | 1.26x | 1.24x | 6.40x | 7.83x | 1.16x |
| 8 | 1.25x | 1.26x | 8.40x | 7.96x | 1.17x |
| 10 | 1.25x | 1.31x | 14.54x | 13.40x | 1.19x |
| 12 | 1.29x | 1.30x | 14.53x | 14.61x | 1.19x |
| 14 | 1.24x | 1.27x | 15.79x | 16.63x | 1.19x |
| 16 | 1.26x | 1.26x | 20.40x | 19.95x | 1.27x |
| 20 | 1.21x | 1.29x | 25.18x | 22.34x | 1.23x |
| 24 | 1.23x | 1.30x | 25.55x | 25.12x | 1.23x |
| 28 | 1.24x | 1.29x | 27.74x | 25.31x | 1.28x |
| 32 | 1.25x | 1.32x | 26.15x | 14.38x | 1.26x |

## GVS absolute runtimes at 32 segments

| Query | AD (ms) | Analytical (ms) | Speedup |
| --- | ---: | ---: | ---: |
| state_jvp | 1.251 | 0.999 | 1.25x |
| state_vjp | 1.309 | 0.995 | 1.32x |
| state_jacfwd | 354.579 | 13.560 | 26.15x |
| state_jacrev | 456.594 | 31.747 | 14.38x |
| rollout_gradient | 12.719 | 10.076 | 1.26x |

## Figure and reproducibility

The combined figure preserves the canonical GPU throughput panel A, including
its shaded size envelopes, colors, legends, and original data provenance. Panel B
uses a linear segment-count axis, logarithmic speedup, shared query colors,
PCS solid lines/circles, and GVS dashed lines/squares. All 130 comparisons are
included, with no failure notice or omitted GVS Jacobians.

```sh
export PYTHONPATH=/path/to/soromox-at-032bc865/src
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 python paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems gvs --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --atol 2e-5 --output paper_results/secIVc_differentiation/data/gvs_cpu_drl_hpz2_articulated.json
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_pr276_retained.json \
    paper_results/secIVc_differentiation/data/gvs_cpu_drl_hpz2_articulated.json \
  --systems pcs gvs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 --force
```

The raw GVS JSON/CSV, execution log, and exit status are preserved beside the
retained PCS data. Figure PDF/PNG/SVG and input/source provenance are in
`outputs/drl_hpz2/computational_performance.*`.
Seventeen plot/query/data validation tests pass. No Overleaf files are changed.
