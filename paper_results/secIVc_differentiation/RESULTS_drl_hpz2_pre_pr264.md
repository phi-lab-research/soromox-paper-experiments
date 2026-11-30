# Expanded PCS CPU evaluation on drl-hpz2

> Archived evaluation of SoRoMoX d82e081, before PR #264. The figure described
> here has been superseded; see [the current run notes](RESULTS_drl_hpz2.md).

The current figure uses a fresh, uninterrupted sweep of **65 cases**: all five
queries at N = 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, and 32. It does not
combine timings from the earlier six-size sweep. All six strain components are
active in every segment, with identity actuation and five Gauss points. The
shared model factory adds fixed-length segments, so total length grows with N.

Panel B uses a **linear segment-count axis**, with major ticks at 1, 8, 16, 24,
and 32, markers at every measured size, and straight connections. Its speedup
axis remains logarithmic. Panel A retains the canonical GPU plot, including
shaded size envelopes, colors, line styles, markers, and both legends.

## Measurement protocol

Hardware: Intel Core Ultra 9 285K on drl-hpz2, pinned to performance core 3.
A short pre-run load check found that core approximately 99.5% idle. The host
was not reserved exclusively; other workloads could still affect timings.
The existing GPU panel uses the archived RTX 5090 measurements.

SoRoMoX source: d82e0814cb0e1c5887499248876092df82039319. The remote experiments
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
checkpointed. `data/pcs_cpu_drl_hpz2_expanded.json` contains the complete grid,
raw samples, numerical agreement measures, compilation times, and provenance;
the corresponding CSV contains summary timings. The log and exit-status files
are retained as execution records.

## Numerical validation

All 65 cases pass the same documented elementwise criterion used for the
previous workstation results: rtol=1e-7, atol=2e-5. The tolerance was not changed
during the expanded sweep.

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

For the expanded sweep, the largest absolute derivative difference is 6.02305e-05,
and the largest recorded scale-normalized difference is 6.98282e-10.
The elementwise tolerance includes both absolute and relative terms.

## Speedups

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.12x | 0.98x | 1.27x | 1.11x | 1.28x |
| 2 | 1.16x | 0.95x | 1.28x | 1.12x | 1.13x |
| 4 | 1.15x | 0.94x | 1.33x | 1.03x | 1.07x |
| 6 | 1.13x | 0.96x | 1.39x | 0.97x | 1.06x |
| 8 | 1.14x | 0.96x | 1.20x | 1.03x | 1.05x |
| 10 | 1.14x | 1.02x | 1.22x | 1.02x | 1.05x |
| 12 | 1.04x | 1.04x | 2.29x | 10.55x | 1.44x |
| 14 | 1.17x | 2.05x | 2.55x | 11.70x | 1.66x |
| 16 | 1.21x | 1.70x | 3.03x | 13.66x | 2.04x |
| 20 | 1.46x | 4.03x | 3.65x | 19.37x | 3.77x |
| 24 | 2.60x | 2.66x | 4.85x | 26.68x | 5.53x |
| 28 | 1.83x | 9.00x | 5.65x | 31.64x | 5.80x |
| 32 | 2.04x | 11.14x | 6.60x | 41.12x | 5.04x |

Each speedup compares the same query and differentiation direction. The
reverse-mode Jacobian speedup is not a comparison against the fastest AD
Jacobian method. Near-unity differences should be interpreted with the raw
sample variability in mind. The JVP/VJP curves are not monotonic: in particular,
the raw AD samples around 20–24 segments show noticeable variation. Connecting
measured medians does not establish a smooth scaling law.

The pinned PCS implementation changes its state-derivative rule above 64
velocities (`src/soromox/systems/pcs/_derivatives.py`,
`FUSED_STATE_MAX_VELOCITIES = 64`). With all six strains active, the threshold
is crossed at 11 segments. The new 10- and 12-segment measurements bracket this
implementation boundary. A bend near that boundary can therefore reflect
algorithm selection, rather than smooth asymptotic scaling alone.

## Earlier evidence retained

The earlier six-size sweep, its numerical diagnostics, strict failures on
M4 Max and drl-hpz2, and the separately completed 32-segment rollout case remain
archived. `pcs_cpu_drl_hpz2_complete.json` identifies and hashes the two original
runs used in that earlier 30-case dataset. The expanded figure uses none of
those timings; its input manifest points only to the new 65-case dataset.

## Reproduce

Run from the experiments checkout on drl-hpz2, selecting the pinned source:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=/tmp/soromox-pcs-cpu-source/src taskset -c 3 \
  /home/mstolzle/src/soromox/.venv/bin/python \
  paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems PCS --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --queries state_jvp state_vjp state_jacfwd state_jacrev rollout_gradient \
  --atol 2e-5 --output /path/to/new-run.json
```

Generate the combined figure:

```bash
python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_expanded.json \
  --systems pcs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2 \
  --force
```

Only the experiments repository contains results and figures; nothing is
copied into Overleaf.
