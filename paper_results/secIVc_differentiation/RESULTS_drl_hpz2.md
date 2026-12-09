# PCS and GVS CPU derivatives on drl-hpz2 with PR #276

All **130 requested cases were attempted**: PCS and GVS, five queries, and
N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32. **120 passed** numerical
agreement checks: all 65 PCS cases and 55 GVS cases. The ten GVS full-Jacobian
cases at N >= 16 failed. The benchmark correctly exited with status **1**.
This is a completed evaluation with validation failures, not an all-passing run.

## Source and protocol

- [SoRoMoX PR #276](https://github.com/phi-lab-research/soromox/pull/276), pinned
  to `a7ff601a86909740119eb9f82031394fe2b0f232`. This draft PR includes the GVS analytical
  derivative implementation from its PR #273 base and reuses motion preparation.
  Both systems were measured at this same clean source revision.
- Intel Core Ultra 9 285K on drl-hpz2, pinned to performance core 3. The host was
  not reserved exclusively; other workloads can affect timings.
- Python 3.12.13, JAX/JAXlib 0.11.0, FP64 CPU.
  The installed distribution version alone does not identify the code;
  `PYTHONPATH` selected the pinned source checkout.
- All six strains active in every segment, identity actuation, five Gauss points.
  GVS uses fixed joints and a zero-order Legendre strain basis. The shared
  factories retain different geometry/materials (PCS length 0.1 m per segment;
  GVS 0.25 m). Increasing N increases total length. Compare speedup within each
  model; these are not identical physical robots.
- Three warmups, ten alternating blocks of five synchronized calls per mode.
  Compilation is excluded from timings and recorded separately.
- Seed zero; state perturbations have standard deviation 1e-3. Parameters remain
  fixed. The rollout loss is mean squared final state after eight explicit Euler
  steps of 1e-4 s, differentiated with respect to initial state and controls.
- The remote experiments checkout was `bd11cd73e073ed4e7264033ecd4b95f52ef3334f`.
  Its generator and factory hashes match this PR's scripts. Source revision,
  dirty state, runtime versions, hashes, and CPU affinity are recorded per case.

PR #276 was rebased to `main` during the run, producing head
`2bfad39d2b66382b56fb40460f50d231149a158e`. The timings remain attributed to
`a7ff601a`, which was the PR head at launch. A source comparison found only GVS
class-member reordering, a private linear-action specification class rename and
docstring change, and lockfile metadata. The GVS core AST is identical after
normalizing class-member ordering; derivative kernel files are unchanged. No
measurements are relabeled as having run on the later commit. Dependencies were
supplied by the recorded environment, not re-resolved from the changed lockfile.

## Numerical validation and missing timings

The established criterion remains **rtol=1e-7, atol=2e-5**. No tolerances were
relaxed. The generator checks finiteness and numerical agreement before timing;
failed cases therefore have **no accepted timing or speedup**. Their complete
errors are retained in the JSON and log. The CSV contains only the 120 successes.

| GVS N | Query | Mismatched entries | Maximum absolute difference among violations |
| --- | --- | --- | --- |
| 16 | state_jacfwd | 2 / 36864 (0.00543%) | 3.22254507e-05 |
| 16 | state_jacrev | 2 / 36864 (0.00543%) | 3.22262716e-05 |
| 20 | state_jacfwd | 91 / 57600 (0.158%) | 0.00030645 |
| 20 | state_jacrev | 91 / 57600 (0.158%) | 0.0003062 |
| 24 | state_jacfwd | 301 / 82944 (0.363%) | 0.00064868 |
| 24 | state_jacrev | 301 / 82944 (0.363%) | 0.00064876 |
| 28 | state_jacfwd | 810 / 112896 (0.717%) | 0.00143738 |
| 28 | state_jacrev | 822 / 112896 (0.728%) | 0.00143784 |
| 32 | state_jacfwd | 1385 / 147456 (0.939%) | 0.00270261 |
| 32 | state_jacrev | 1518 / 147456 (1.03%) | 0.00268962 |

The cause of these discrepancies is not established by this benchmark. They
must not be dismissed as floating-point effects or treated as validated speedup
results. Agreement for JVP/VJP does not certify every full-Jacobian entry.
Further numerical investigation in SoRoMoX is needed before making performance
claims for the omitted large GVS Jacobians. No source fixes or runtime overrides
were applied during this evaluation.

Among passing cases, maximum absolute/scale-normalized discrepancies were:

- PCS: 1.14706e-05 / 4.91223e-10.
- GVS: 0.0005734 / 1.43829e-09.

Passing comparisons establish agreement with ordinary AD, not independent
physical accuracy or uniformly accurate near-zero entries. Historical precision
checks were not repeated in this performance sweep.

## Speedups

Speedup is median AD runtime divided by median custom-mode runtime, comparing the
same query and differentiation direction. `Failed` means numerical validation
failed, not zero speedup. Raw samples are retained without filtering; medians can
be non-monotonic on a shared workstation.

### PCS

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

At 32 segments, comparing the fastest measured full-Jacobian method in each mode
gives **60.84x**. Reverse-to-reverse speedup is not relative to the fastest
AD Jacobian method.

### GVS

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.23x | 1.38x | 1.60x | 1.74x | 1.41x |
| 2 | 1.30x | 1.51x | 2.86x | 2.58x | 1.50x |
| 4 | 1.40x | 1.60x | 6.67x | 5.89x | 1.52x |
| 6 | 1.47x | 1.74x | 11.51x | 10.06x | 1.59x |
| 8 | 1.59x | 1.81x | 20.76x | 21.98x | 1.74x |
| 10 | 2.27x | 1.89x | 30.87x | 33.44x | 2.44x |
| 12 | 2.59x | 2.05x | 37.52x | 37.50x | 2.10x |
| 14 | 1.77x | 2.14x | 42.07x | 39.31x | 2.24x |
| 16 | 2.59x | 2.29x | Failed | Failed | 2.44x |
| 20 | 1.88x | 3.66x | Failed | Failed | 2.76x |
| 24 | 1.97x | 2.83x | Failed | Failed | 4.47x |
| 28 | 2.07x | 3.14x | Failed | Failed | 4.94x |
| 32 | 2.20x | 3.38x | Failed | Failed | 5.25x |

## Figure and artifacts

The combined figure keeps the canonical GPU panel A, including shaded size
envelopes and legends. CPU panel B plots both systems in the same axes:
PCS uses solid lines/circles, GVS dashed lines/squares; query colors stay fixed.
Segment count is linear and speedup logarithmic. The failed GVS Jacobians have
no markers or interpolated lines at N >= 16. A visible notice flags the ten
omitted comparisons. The caption identifies their scope.

The plotter rejects failed runs by default. The explicit `--allow-failed-cases`
option allows only recorded omissions, preserves gaps in curves, retains failed
case identifiers in provenance, and adds the notice. Unrecorded missing cases,
duplicate success/failure records, invalid samples, and incompatible settings
remain errors. This does not relax numerical validation.

New artifacts: `data/pcs_gvs_cpu_drl_hpz2_pr276.{json,csv,log,exit}`.
Trailing whitespace is removed from the tracked log; the original log remains
on drl-hpz2 under `/home/mstolzle/benchmark-results/pcs-gvs-cpu-pr276-2026-12-09/`.
Figure: `outputs/drl_hpz2/computational_performance.{pdf,png,svg,json}`.
Earlier data remain unchanged; the previous merged-PR-264 notes are preserved in
`RESULTS_drl_hpz2_pre_pr276.md`. None of the historical timings enter this figure.

## Reproduce

From the experiments checkout, select a clean source checkout at `a7ff601a86909740119eb9f82031394fe2b0f232`:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=/tmp/soromox-pr276-benchmark/src taskset -c 3 \
  /home/mstolzle/src/soromox/.venv/bin/python \
  paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems GVS PCS --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --queries state_jvp state_vjp state_jacfwd state_jacrev rollout_gradient \
  --rtol 1e-7 --atol 2e-5 --output /path/to/new-run.json
```

```bash
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_gvs_cpu_drl_hpz2_pr276.json \
  --systems pcs gvs --allow-failed-cases \
  --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 --force
```

This update edits only the experiments repository; it does not copy or edit
files in Overleaf.
