# PCS and GVS CPU derivatives on drl-hpz2

All **130 newly measured comparisons pass**: 13 segment counts and five queries
for each system, at `rtol=1e-7, atol=2e-5`. Both runs exited with status 0.
Both ordinary AD and analytical mode now use spatial block elimination on CPU.
The figure uses strict validation and includes every measured case.

## Source and protocol

- PCS: [SoRoMoX PR #279](https://github.com/phi-lab-research/soromox/pull/279),
  clean numerical source `2229cb4448c7ac5a9d3e966d4d4c238d4e733285`. The later `2b93d442` commit
  only corrects a docstring and adds a parameter-fallback test; executable
  operations are unchanged.
- GVS: [SoRoMoX PR #278](https://github.com/phi-lab-research/soromox/pull/278),
  clean source `9d7546c6e4e1ded2187563a3efacc566dcee1ae5`. Zero-order polynomial chains use
  structurally selected constant-strain analytical formulas. Other GVS bases
  retain the general path.
- N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32.
- drl-hpz2, Intel Core Ultra 9 285K, CPU core 7 for PCS and core 6 for GVS.
  Python 3.12.13, JAX/JAXlib 0.11.0, FP64. The workstation was shared.
- All six strains active in every segment, identity actuation, five Gauss points.
  GVS uses fixed joints and a zero-order Legendre basis. Established geometries
  and materials are preserved: PCS length 0.1 m per segment, GVS 0.25 m.
  Ratios compare differentiation modes within each model, not identical physical
  robots across families. Total length grows with segment count.
- Three warmups and ten alternating blocks of five synchronized calls per mode.
  Compilation is excluded and recorded separately. Samples are not filtered.
- Seed zero, state perturbation standard deviation 1e-3. Rollout loss is the mean
  squared final state after eight Euler steps of 1e-4 s, differentiated with
  respect to initial state and controls. Physical parameters are fixed.
- Generator SHA256 `96195943eabdc3772d93f0dc9049fc2ccd222f00d15d61459792316aba57b26c`;
  factory SHA256 `a6bf3c67ea6e6501b138b61c0cf37a19ac8f9c5dbb802de9263bb9e0060b8397`.
  Both match the scripts in this PR. Execution used copied experiment scripts,
  so the recorded experiments Git revision is null; source revisions, script
  hashes, CPU affinity, runtime versions, and raw samples remain recorded.

## Numerical validation

Both full sweeps pass without tolerance relaxation, regularization, residual
corrections, or segment-count switches. All 384 state columns at N=32 were also
checked against independent NumPy extended-precision complex-step references.
Maximum analytical Jacobian errors are 4.47e-6 for PCS and 3.03e-6 for GVS,
with zero violating entries. See [validation details](GVS_STABILITY.md).

Maximum PCS AD/custom absolute difference: **2.83584e-06**.

Maximum GVS AD/custom absolute difference: **3.08933e-06**.

## Speedups

Each ratio is median AD runtime / median analytical runtime for the same query.
Both modes benefit from the spatial solver. Connecting lines are visual guides;
small timing differences can reflect host load.

### PCS

| N | State JVP | State VJP | Forward Jacobian | Reverse Jacobian | Rollout gradient |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.40× | 1.38× | 1.27× | 1.75× | 1.77× |
| 2 | 1.51× | 1.66× | 2.11× | 7.82× | 1.84× |
| 4 | 1.66× | 1.89× | 4.23× | 10.03× | 2.04× |
| 6 | 1.71× | 2.05× | 7.08× | 28.87× | 2.11× |
| 8 | 1.77× | 2.10× | 13.40× | 28.05× | 2.13× |
| 10 | 1.80× | 2.14× | 18.34× | 33.84× | 2.24× |
| 12 | 1.86× | 2.18× | 17.76× | 34.29× | 2.82× |
| 14 | 1.87× | 2.25× | 16.64× | 36.32× | 2.71× |
| 16 | 1.91× | 2.18× | 19.41× | 51.13× | 2.27× |
| 20 | 1.88× | 2.26× | 30.35× | 48.08× | 2.26× |
| 24 | 1.90× | 2.24× | 28.66× | 47.06× | 2.21× |
| 28 | 1.90× | 2.28× | 28.82× | 46.10× | 2.41× |
| 32 | 1.92× | 2.32× | 15.60× | 26.42× | 2.34× |

| Query at N=32 | AD (ms) | Analytical (ms) | Speedup |
| --- | ---: | ---: | ---: |
| State JVP | 1.621 | 0.843 | 1.92× |
| State VJP | 1.857 | 0.801 | 2.32× |
| Forward Jacobian | 385.695 | 24.721 | 15.60× |
| Reverse Jacobian | 863.457 | 32.681 | 26.42× |
| Rollout gradient | 17.966 | 7.694 | 2.34× |

### GVS

| N | State JVP | State VJP | Forward Jacobian | Reverse Jacobian | Rollout gradient |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.26× | 1.52× | 1.54× | 1.46× | 1.70× |
| 2 | 1.31× | 1.52× | 2.33× | 1.85× | 1.67× |
| 4 | 1.35× | 1.47× | 4.71× | 8.62× | 1.68× |
| 6 | 1.42× | 1.58× | 7.14× | 9.02× | 1.58× |
| 8 | 1.46× | 1.60× | 9.98× | 11.97× | 1.69× |
| 10 | 1.46× | 1.62× | 13.90× | 14.28× | 1.69× |
| 12 | 1.48× | 1.62× | 14.65× | 16.85× | 1.69× |
| 14 | 1.50× | 1.64× | 16.18× | 17.96× | 1.67× |
| 16 | 1.50× | 1.67× | 20.16× | 21.45× | 1.65× |
| 20 | 1.46× | 1.67× | 24.62× | 26.64× | 1.72× |
| 24 | 1.45× | 1.66× | 27.37× | 25.58× | 1.71× |
| 28 | 1.48× | 1.66× | 27.03× | 25.53× | 1.69× |
| 32 | 1.46× | 1.68× | 25.03× | 13.50× | 1.69× |

| Query at N=32 | AD (ms) | Analytical (ms) | Speedup |
| --- | ---: | ---: | ---: |
| State JVP | 1.227 | 0.842 | 1.46× |
| State VJP | 1.333 | 0.794 | 1.68× |
| Forward Jacobian | 321.984 | 12.863 | 25.03× |
| Reverse Jacobian | 405.099 | 29.997 | 13.50× |
| Rollout gradient | 12.451 | 7.389 | 1.69× |

## Reproduction and figure

Select the corresponding clean source checkout for each run:

```sh
export PYTHONPATH=/path/to/soromox/src
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
# Use --systems pcs and core 7 with the PCS checkout, or gvs and core 6 with GVS.
taskset -c 7 python paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems pcs --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --atol 2e-5 --output paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_spatial.json
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_spatial.json \
    paper_results/secIVc_differentiation/data/gvs_cpu_drl_hpz2_spatial.json \
  --systems pcs gvs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 --force
```

The combined figure retains panel A's GPU throughput data, shaded envelopes,
colors, and legends. Panel B retains its linear segment axis and logarithmic
speedup axis, with query colors shared across PCS solid lines/circles and GVS
dashed lines/squares. The PDF/PNG/SVG and input hashes are in `outputs/drl_hpz2`.
Raw JSON/CSV, execution logs, and exit statuses are in `data`.

Fifteen plotting/query validation tests pass. The figure audit records CPU
affinity per system and rejects affinity changes within a system. GPU input
provenance, drawing code, colors, legends, envelopes, and figure dimensions
match the preceding figure.
