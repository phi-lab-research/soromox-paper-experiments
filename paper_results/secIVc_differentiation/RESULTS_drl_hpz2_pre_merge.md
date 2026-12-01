# PCS CPU evaluation on drl-hpz2 with SoRoMoX PR #264

The current figure uses a fresh, uninterrupted sweep of **65 cases**: all five
queries at N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, and 32. It does not
combine timings from any earlier sweep. All six strain components are
active in every segment, with identity actuation and five Gauss points. The
shared model factory adds fixed-length segments, so total length grows with N.

Panel B uses a **linear segment-count axis**, with major ticks at 1, 8, 16, 24,
and 32, markers at every measured size, and straight connections. Its speedup
axis remains logarithmic. The CPU panel reserves additional vertical space above
the data so the earlier Jacobian speedups do not overlap the query legend.
Panel A retains the canonical GPU plot, including shaded size envelopes, colors,
line styles, markers, and both legends.

## Measurement protocol

Hardware: Intel Core Ultra 9 285K on drl-hpz2, pinned to performance core 3.
A short pre-run load check found that core approximately 99.5% idle. The host
was not reserved exclusively; other workloads could still affect timings.
The existing GPU panel uses the archived RTX 5090 measurements.

SoRoMoX source: 70ddbde6d01c4868f73e8b4fe9f4c3d738e4a8b6. The remote experiments
checkout was bd11cd73e073ed4e7264033ecd4b95f52ef3334f; its benchmark generator
matches the version in this PR. Actual per-case revisions and generator/factory
hashes are recorded in JSON. JAX/JAXlib 0.11.0, Python 3.12.13, FP64, JAX CPU.
The installed SoRoMoX distribution reports 0.5.0, but PYTHONPATH selects the
pinned source checkout; the source revision identifies the implementation.

Three warmups precede ten blocks of five synchronized calls per mode, with
alternating mode order. Speedup is median AD time divided by median custom-mode
time; compilation is excluded and recorded separately. The rollout loss is the
mean squared final packed state after eight explicit Euler steps of 1e-4 s,
differentiated with respect to initial state and the control sequence. Physical
parameters stay fixed. State and direction initialization use seed zero.

The persistent launcher saved a progress log and exit status; every case was
checkpointed. `data/pcs_cpu_drl_hpz2_pr264.json` contains the complete grid,
raw samples, numerical agreement measures, compilation times, and provenance;
the corresponding CSV contains summary timings. The log and exit-status files
are retained as execution records.

## Numerical validation

All 65 cases pass the same documented elementwise criterion used for the
previous workstation results: rtol=1e-7, atol=2e-5. The tolerance was not changed
during the expanded sweep.

Historical diagnostics below come from the pre-PR-264 source revision
(d82e081); they were not repeated as part of this run.

The original stricter atol=1e-8 rejected the full Jacobians at N=16 and N=32
on both CPUs. The strict run records remain included. Independent CPU
cross-checks on drl-hpz2 found an inertia-matrix condition number of about
7.44e7 at N=32. Plain forward and reverse AD themselves differ by up to 8.79e-6,
with relative Frobenius error 5.90e-13. The corresponding custom-versus-AD
comparisons have smaller maximum differences, 4.46e-6 and 7.78e-6, and relative
Frobenius errors 3.84e-13 and 5.05e-13. This supports accommodating numerical
roundoff, but does not establish high relative accuracy for individual near-zero
entries. The diagnostic values are preserved in
`data/pcs_cpu_drl_hpz2_jacobian_diagnostics.json`.

For the expanded sweep, the largest absolute derivative difference is 7.78394e-06,
and the largest recorded scale-normalized difference is 6.98282e-10.
The elementwise tolerance includes both absolute and relative terms.
The SSH monitor disconnected twice; the persistent benchmark continued without
a restart and finished with exit code zero.

## Speedups

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.61x | 0.71x | 0.51x | 0.64x | 0.67x |
| 2 | 0.63x | 0.63x | 0.66x | 0.74x | 0.58x |
| 4 | 0.74x | 0.68x | 0.79x | 1.60x | 0.78x |
| 6 | 0.81x | 0.77x | 1.10x | 4.33x | 0.88x |
| 8 | 0.90x | 0.83x | 2.22x | 9.69x | 0.99x |
| 10 | 0.98x | 0.95x | 1.99x | 13.34x | 1.16x |
| 12 | 1.05x | 1.05x | 2.34x | 9.71x | 1.69x |
| 14 | 1.15x | 2.03x | 2.58x | 12.43x | 1.61x |
| 16 | 1.27x | 1.52x | 3.09x | 15.05x | 1.87x |
| 20 | 1.44x | 3.26x | 3.78x | 19.82x | 3.52x |
| 24 | 1.64x | 4.07x | 4.69x | 25.96x | 4.54x |
| 28 | 1.80x | 8.74x | 5.48x | 32.89x | 5.59x |
| 32 | 2.08x | 11.25x | 6.76x | 43.61x | 5.26x |

Each speedup compares the same query and differentiation direction. The
reverse-mode Jacobian speedup is not a comparison against the fastest AD
Jacobian method. At 32 segments, comparing the fastest measured full-Jacobian
method in each mode gives 7.49x (rather than the 43.61x reverse-to-reverse ratio).
Near-unity differences should be interpreted with the raw sample variability
in mind. Connecting measured medians does not establish a smooth scaling law.

## CPU derivative strategy

This run pins [SoRoMoX PR #264](https://github.com/phi-lab-research/soromox/pull/264)
at commit 70ddbde6d01c4868f73e8b4fe9f4c3d738e4a8b6. The supported analytical CPU
state path uses the contracted inertial-force recurrence at every segment count.
There is no longer a CPU strategy switch at 64 velocities / 11 full-strain
segments. GPU routing and model-parameter fallbacks are preserved by that change;
this benchmark differentiates only state and controls, with model parameters fixed.

Small-system analytical overhead remains visible in speedups below one. Around
12 segments is performance guidance for this setup, not an implementation cutoff
or a universal crossover. The crossover depends on the query and hardware.

## Earlier evidence retained

The previous 65-case sweep at d82e081 remains in
`data/pcs_cpu_drl_hpz2_expanded.json` and its accompanying CSV/log/exit files;
its original interpretation is archived in `RESULTS_drl_hpz2_pre_pr264.md`.
That source selected different CPU recurrences above 64 velocities. Its timing
curves must not be interpreted as measurements of PR #264.

The earlier six-size sweep, numerical diagnostics, strict failures on M4 Max
and drl-hpz2, and separately completed 32-segment rollout case remain archived.
`pcs_cpu_drl_hpz2_complete.json` identifies and hashes the two original runs used
in that earlier 30-case dataset. The current figure uses none of those timings;
its input manifest points only to `pcs_cpu_drl_hpz2_pr264.json`.

## Reproduce

Run from the experiments checkout on drl-hpz2, selecting the pinned source:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=/tmp/soromox-pcs-cpu-pr264/src taskset -c 3 \
  /home/mstolzle/src/soromox/.venv/bin/python \
  paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems PCS --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --queries state_jvp state_vjp state_jacfwd state_jacrev rollout_gradient \
  --atol 2e-5 --output /path/to/new-run.json
```

Generate the combined figure:

```bash
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_pr264.json \
  --systems pcs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 \
  --force
```

Only the experiments repository contains results and figures; nothing is
copied into Overleaf.
