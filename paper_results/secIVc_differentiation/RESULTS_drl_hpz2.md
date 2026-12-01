# PCS CPU evaluation on drl-hpz2 with merged SoRoMoX code

The current figure uses a new complete sweep of **65 cases**: all five queries
at N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32. All six strains are active in every segment,
with identity actuation and five Gauss points. Adding segments increases total
length; this is not refinement of a fixed-length rod.

SoRoMoX source is `48903ad85c25dede3ff9a94dcd51a9bfa7a04d5e`, the merged PR #264 revision of `main`.
Supported CPU state derivatives use the contracted recurrence at every size;
there is no segment-count or velocity-count strategy switch. No experimental
GPU recurrence overrides are used in this run.

## Measurement protocol

- Intel Core Ultra 9 285K on drl-hpz2, pinned to performance core 3.
- FP64, JAX/JAXlib 0.11.0, Python 3.12.13, JAX CPU.
- Three warmups, ten alternating timing blocks of five synchronized calls per
  mode. Compilation is excluded and recorded separately.
- State perturbations have standard deviation 1e-3, with seed zero. Both modes
  receive identical inputs. Physical parameters remain fixed.
- The rollout gradient is with respect to initial state and controls through
  eight explicit Euler steps of 1e-4 s, using mean squared final state as loss.
- The host was lightly loaded at launch but was not reserved exclusively.

The loaded source checkout was clean. The remote experiments revision was
`bd11cd73e073ed4e7264033ecd4b95f52ef3334f`; its generator and factory
hashes match the scripts used by this experiments PR. Per-case metadata records
both revisions, hashes, CPU affinity, and runtime versions. The installed
SoRoMoX distribution reports 0.5.0; `PYTHONPATH` selects the merged source above.

`data/pcs_cpu_drl_hpz2_merged.json` contains all raw samples, compilation times,
compiler temporary-memory estimates, numerical comparisons, and provenance.
The corresponding CSV, execution log, and exit status are retained. The run
completed with exit code zero and no failed cases.

## Numerical validation

All 65 cases passed the established elementwise criterion
`rtol=1e-7, atol=2e-5`; tolerances were unchanged. The largest absolute difference
was 7.78394e-06; the largest recorded scale-normalized difference was
6.98282e-10. All saved derivatives passed the generator's finiteness checks.

These comparisons establish agreement with ordinary AD, not independent
physical accuracy or uniformly high relative accuracy for near-zero entries.
Historical strict-tolerance failures and independent numerical diagnostics are
preserved in the earlier data and notes; they were not rerun as part of this
performance sweep. In particular, the earlier CPU conditioning investigation
is recorded in `data/pcs_cpu_drl_hpz2_jacobian_diagnostics.json`.

## Speedups

Speedup is median AD runtime divided by median custom-mode runtime.

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.57x | 0.74x | 0.50x | 0.63x | 0.67x |
| 2 | 0.62x | 0.64x | 0.66x | 0.74x | 0.56x |
| 4 | 0.76x | 0.67x | 0.80x | 1.75x | 0.78x |
| 6 | 0.82x | 0.76x | 1.07x | 4.29x | 0.88x |
| 8 | 0.89x | 0.82x | 2.26x | 9.68x | 1.00x |
| 10 | 0.97x | 0.94x | 1.96x | 12.45x | 1.15x |
| 12 | 1.04x | 1.04x | 2.29x | 10.01x | 1.73x |
| 14 | 1.16x | 2.11x | 2.62x | 12.73x | 1.49x |
| 16 | 1.26x | 1.46x | 3.08x | 15.59x | 2.17x |
| 20 | 1.44x | 2.59x | 3.74x | 20.45x | 3.38x |
| 24 | 2.40x | 2.63x | 4.80x | 27.15x | 4.47x |
| 28 | 1.82x | 9.07x | 5.57x | 32.97x | 5.45x |
| 32 | 2.05x | 10.67x | 6.75x | 43.42x | 5.07x |

Each column compares the same query and differentiation direction. At 32
segments, comparing the fastest measured full-Jacobian method in each mode gives
**7.64x**. The reverse-to-reverse ratio is not a comparison with the
fastest AD Jacobian. Interpret near-unity ratios using the raw sample variation;
connecting measured medians does not imply a smooth scaling law.

Some ordinary-AD timings vary substantially within this run. At N=24, JVP
samples range from 2.07 to 3.33 ms, while custom samples range from 1.22 to
1.35 ms. At N=20, VJP AD samples range from 2.11 to 5.94 ms. These raw samples
are retained without filtering; the corresponding bumps in the speedup curves
do not identify an implementation switch. The host was not exclusive, and this
run does not isolate the cause of that timing variation.

## Combined figure

Panel A reuses the archived GPU throughput data and canonical plotting function,
including shaded size envelopes, colors, markers, line styles, and legends.
Panel B uses only this new CPU sweep, with a linear segment-count axis and a
logarithmic speedup axis. Every measured size is marked. Query colors and system
styles remain compatible with future GVS data.

The PDF, PNG, SVG, and provenance JSON are in `outputs/drl_hpz2/`.
The figure manifest identifies and hashes the new CPU input.

## Earlier evidence retained

The previous pre-merge PR #264 sweep at `70ddbde6` remains in
`data/pcs_cpu_drl_hpz2_pr264.*`; its original notes are archived in
`RESULTS_drl_hpz2_pre_merge.md`. That revision also used the contracted CPU
recurrence at every size, but did not contain the final merged changes.

The earlier sweep at `d82e081` remains in `data/pcs_cpu_drl_hpz2_expanded.*`
and `RESULTS_drl_hpz2_pre_pr264.md`. That revision used a size-dependent CPU
strategy. All earlier strict failures, diagnostics, and partial runs remain
preserved. None of their timings enter the current figure.

## Reproduce

Select a clean checkout at `48903ad85c25dede3ff9a94dcd51a9bfa7a04d5e` and run from the experiments repo:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=/tmp/soromox-pcs-cpu-merged/src taskset -c 3 \
  /home/mstolzle/src/soromox/.venv/bin/python \
  paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems PCS --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --queries state_jvp state_vjp state_jacfwd state_jacrev rollout_gradient \
  --rtol 1e-7 --atol 2e-5 --output /path/to/new-run.json
```

```bash
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_merged.json \
  --systems pcs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 \
  --force
```

This update edits only the experiments repository; it does not copy or edit
files in Overleaf.
