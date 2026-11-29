# PCS CPU evaluation on drl-hpz2

The completed dataset covers all five queries at 1, 2, 4, 8, 16, and 32
segments. All six strain components are active in each segment; actuation is
identity, with five Gauss points. The shared factory adds fixed-length segments,
so total rod length increases with N.

Hardware: Intel Core Ultra 9 285K, pinned to logical CPU 3 (a performance core).
Other workloads were present on the workstation; the core was selected after
checking its load. This is not an exclusive-host measurement. The archived GPU
panel uses the RTX 5090 dataset already in the experiments repository.

Source: SoRoMoX d82e0814cb0e1c5887499248876092df82039319 and experiments
bd11cd73e073ed4e7264033ecd4b95f52ef3334f. JAX/JAXlib 0.11.0, Python 3.12.13,
FP64, JAX execution backend. The installed distribution reports 0.5.0, but
PYTHONPATH selects the pinned source checkout; use the recorded source revision
rather than the installed distribution version to identify the implementation.

Timing: three warmups, then ten samples of five synchronized calls per mode,
with alternating mode order. Reported speedup is median AD time divided by
median custom-mode time. Compilation is separate. The eight-step explicit-Euler
rollout gradient is with respect to initial state and control sequence; physical
parameters are fixed.

## Numerical validation

The original elementwise rtol=1e-7, atol=1e-8 check rejected the two full-Jacobian
queries at N=16 and N=32 on both the M4 Max and drl-hpz2. Their strict run records
are retained. CPU diagnostics on drl-hpz2 found an inertia-matrix condition
number of approximately 7.44e7 at N=32. Plain forward and reverse AD themselves
differ by up to 8.79e-6, with relative Frobenius error 5.90e-13. Corresponding
custom-versus-AD comparisons have smaller maximum differences, 4.46e-6 and
7.78e-6, and relative Frobenius errors 3.84e-13 and 5.05e-13.

The final run therefore uses the explicitly recorded rtol=1e-7, atol=2e-5.
All 30 cases pass this check. This accommodates observed floating-point
roundoff; it does not establish high relative accuracy of individual near-zero
Jacobian entries. Full numerical diagnostics are in
`pcs_cpu_drl_hpz2_jacobian_diagnostics.json`.

## Interrupted run and completion

The sweep saved 29 cases before the connection/process interruption. The
32-segment rollout gradient was rerun separately with the identical settings,
source revisions, hardware, and affinity. `pcs_cpu_drl_hpz2_complete.json`
contains the 30 original result rows, retaining timestamps and raw samples.
Its `assembly` field identifies and hashes both input runs. Nothing was
interpolated, replaced with synthetic measurements, or combined with M4 timings.
The original partial dataset and completion dataset are preserved.

## Speedups

| N | State JVP | State VJP | Jacobian (forward) | Jacobian (reverse) | Rollout gradient |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.13x | 1.08x | 1.27x | 1.10x | 1.30x |
| 2 | 1.20x | 0.95x | 1.26x | 1.13x | 1.14x |
| 4 | 1.16x | 0.93x | 1.32x | 1.14x | 1.09x |
| 8 | 1.14x | 0.98x | 1.19x | 1.03x | 1.04x |
| 16 | 1.24x | 1.57x | 3.06x | 14.67x | 2.14x |
| 32 | 2.21x | 11.02x | 6.45x | 42.58x | 5.21x |

These are comparisons within each query. The reverse-mode Jacobian speedup is
not a comparison against the fastest available AD Jacobian method.

## Reproduce the full run

From the experiments checkout on drl-hpz2, with the recorded source checkout:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=/tmp/soromox-pcs-cpu-source/src taskset -c 3   /home/mstolzle/src/soromox/.venv/bin/python   paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py   --systems PCS --segment-counts 1 2 4 8 16 32   --queries state_jvp state_vjp state_jacfwd state_jacrev rollout_gradient   --atol 2e-5 --output /path/to/new-run.json
```

Generate the combined review figure:

```bash
python paper_results/secIVc_differentiation/code/plot_computational_performance.py   --derivatives paper_results/secIVc_differentiation/data/pcs_cpu_drl_hpz2_complete.json   --systems pcs --output-dir paper_results/secIVc_differentiation/outputs/drl_hpz2
```

The figure follows the paper style with compact legends in both panels and
the canonical GPU size-envelope shading. In the CPU panel, blue,
teal, gold, burgundy, and orange identify JVP, VJP, forward Jacobian, reverse
Jacobian, and rollout gradient respectively. Values above one favor custom
rules. No figure has been added to Overleaf.
