# PCS and GVS CPU derivatives on drl-hpz2

All **130 freshly measured comparisons pass**: 65 PCS and 65 GVS cases,
covering 13 segment counts and five queries per system at
`rtol=1e-7, atol=2e-5`. Both sweeps exited with status 0.
The figure uses strict validation and includes every measured case.

## Source and protocol

- Both systems use clean [SoRoMoX main `42bd17ef`](https://github.com/phi-lab-research/soromox/commit/42bd17efa1105931185e4f383e0a67d4d15beec2),
  pinned at the start of the run on December 10, 2026. This includes merged PR #279.
  The default `inertia_solver="auto"` selects spatial block elimination on CPU
  for both ordinary AD and analytical mode. PCS uses compact spatial preparation;
  GVS uses its general analytical formulas.
- N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32.
- drl-hpz2, Intel(R) Core(TM) Ultra 9 285K, CPU core 7 for both systems, run sequentially.
  Python 3.12.13, JAX/JAXlib 0.11.0, FP64.
  Core 7 was 0.1% busy during a ten-second preflight sample. The workstation
  was shared; affinity does not imply exclusive reservation.
- All six strains active in every segment, identity actuation, five Gauss points.
  GVS uses fixed joints and a zero-order Legendre basis. Established geometries
  and materials are preserved: PCS length 0.1 m per segment, GVS 0.25 m.
  Ratios compare differentiation modes within each model. Total length grows with N.
- Three warmups and ten alternating blocks of five synchronized calls per mode.
  Compilation is excluded and recorded separately. Raw samples are retained.
- Seed zero, state perturbation standard deviation 1e-3. The rollout loss is the
  mean squared final state after eight Euler steps of 1e-4 s, differentiated
  with respect to initial state and controls. Physical parameters are fixed.
- Clean experiments revision `3a1caf3806e36558c97d46fbd92dabd32a58ad4b`.
  Generator SHA256 `96195943eabdc3772d93f0dc9049fc2ccd222f00d15d61459792316aba57b26c`;
  factory SHA256 `a6bf3c67ea6e6501b138b61c0cf37a19ac8f9c5dbb802de9263bb9e0060b8397`. Both match this PR's scripts.
  The loaded SoRoMoX checkout revision identifies the implementation; the
  installed distribution version is also retained as runtime metadata.

## Numerical validation

The original comparison tolerance is unchanged. All 384 state columns at N=32
were captured again for both systems and checked against the independent
extended-precision reference. Both Jacobian directions and both differentiation
modes pass. See [validation details](GVS_STABILITY.md).

Maximum PCS AD/analytical absolute difference: **2.54828e-06**.

Maximum GVS AD/analytical absolute difference: **3.08933e-06**.

## Speedups

Each ratio is median AD runtime / median analytical runtime for the same query.
Connecting lines are visual guides; small timing differences can reflect host load.

### PCS

| N | State JVP | State VJP | Forward Jacobian | Reverse Jacobian | Rollout gradient |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.24× | 1.17× | 1.58× | 1.26× | 1.36× |
| 2 | 1.22× | 1.38× | 2.45× | 1.77× | 1.35× |
| 4 | 1.30× | 1.42× | 4.60× | 2.96× | 1.34× |
| 6 | 1.34× | 1.46× | 7.87× | 6.20× | 1.33× |
| 8 | 1.34× | 1.42× | 9.40× | 7.78× | 1.36× |
| 10 | 1.35× | 1.43× | 14.09× | 9.89× | 1.40× |
| 12 | 1.35× | 1.40× | 14.82× | 13.33× | 1.71× |
| 14 | 1.34× | 1.47× | 15.90× | 11.31× | 1.35× |
| 16 | 1.36× | 1.42× | 16.02× | 18.27× | 1.84× |
| 20 | 1.36× | 1.41× | 23.20× | 18.78× | 1.42× |
| 24 | 1.37× | 1.41× | 27.22× | 18.96× | 1.42× |
| 28 | 1.36× | 1.42× | 27.32× | 18.87× | 1.37× |
| 32 | 1.35× | 1.41× | 14.25× | 9.79× | 1.47× |

| Query at N=32 | AD (ms) | Analytical (ms) | Speedup |
| --- | ---: | ---: | ---: |
| State JVP | 1.106 | 0.819 | 1.35× |
| State VJP | 1.116 | 0.789 | 1.41× |
| Forward Jacobian | 346.171 | 24.286 | 14.25× |
| Reverse Jacobian | 292.115 | 29.835 | 9.79× |
| Rollout gradient | 11.662 | 7.943 | 1.47× |

### GVS

| N | State JVP | State VJP | Forward Jacobian | Reverse Jacobian | Rollout gradient |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.20× | 1.26× | 1.58× | 1.52× | 1.30× |
| 2 | 1.21× | 1.25× | 2.38× | 2.04× | 1.22× |
| 4 | 1.25× | 1.26× | 4.42× | 7.33× | 1.17× |
| 6 | 1.25× | 1.25× | 6.80× | 6.14× | 1.21× |
| 8 | 1.24× | 1.26× | 9.27× | 8.77× | 1.21× |
| 10 | 1.24× | 1.27× | 15.89× | 14.92× | 1.41× |
| 12 | 1.24× | 1.28× | 17.98× | 23.15× | 1.21× |
| 14 | 1.26× | 1.27× | 15.86× | 18.55× | 1.20× |
| 16 | 1.25× | 1.29× | 20.18× | 18.97× | 1.22× |
| 20 | 1.24× | 1.29× | 24.90× | 23.39× | 1.23× |
| 24 | 1.26× | 1.27× | 26.27× | 25.23× | 1.23× |
| 28 | 1.24× | 1.30× | 28.30× | 26.94× | 1.23× |
| 32 | 1.24× | 1.32× | 26.22× | 14.81× | 1.30× |

| Query at N=32 | AD (ms) | Analytical (ms) | Speedup |
| --- | ---: | ---: | ---: |
| State JVP | 1.216 | 0.979 | 1.24× |
| State VJP | 1.347 | 1.021 | 1.32× |
| Forward Jacobian | 354.565 | 13.521 | 26.22× |
| Reverse Jacobian | 452.769 | 30.573 | 14.81× |
| Rollout gradient | 13.215 | 10.140 | 1.30× |

## Reproduction and figure

Check out SoRoMoX `42bd17efa1105931185e4f383e0a67d4d15beec2`, then run each family:

```sh
export PYTHONPATH=/path/to/soromox/src
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
for family in pcs gvs; do
  taskset -c 7 python paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
    --systems "$family" --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
    --atol 2e-5 \
    --output "paper_results/secIVc_differentiation/data/${family}_cpu_drl_hpz2_spatial.json"
done
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_spatial.json \
    paper_results/secIVc_differentiation/data/gvs_cpu_drl_hpz2_spatial.json \
  --systems pcs gvs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 --force
```

Use new result paths or `--force` when replacing existing datasets.
Raw JSON/CSV, execution logs, and exit statuses are in `data`.
The combined figure retains panel A's GPU measurements, shaded size envelopes,
colors, and legends. Panel B retains a linear segment axis and logarithmic
speedup axis, with query colors shared across PCS solid lines/circles and GVS
dashed lines/squares. PDF/PNG/SVG and input hashes are in `outputs/drl_hpz2`.

Fifteen query/plotting tests pass. The figure audit checks every measured pair,
source revision, hardware/software setting, and CPU affinity. GPU input and
drawing-code hashes match the preceding figure. Panel A is pixel-identical
when both PDFs are rendered at the same resolution. All 224 canonical paper
artifacts also match their manifest when the LFS contents are hydrated.
