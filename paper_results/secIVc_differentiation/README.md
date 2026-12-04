# Section IVc: CPU differentiation

Compare ordinary AD with optional analytical rules for forward dynamics. The
combined paper figure pairs the existing GPU batch-throughput measurements with
CPU derivative speedup versus segment count. No figure is copied to Overleaf.

## Setup

Use a SoRoMoX checkout containing the derivative support from merged PR #261.
The current workstation figure uses merged PR #264 at
`48903ad85c25dede3ff9a94dcd51a9bfa7a04d5e`, which uses contracted CPU state
derivatives at every size. See [the run notes](RESULTS_drl_hpz2.md) for the pinned
source, results, and reproduction commands. The experiments project's
published `soromox==0.6.0` dependency alone does not identify that implementation.
After installing the project environment, point `PYTHONPATH` at the desired
checkout's `src` directory (or install that checkout into your environment):

```bash
export PYTHONPATH=/absolute/path/to/soromox/src
uv run python -c 'from soromox import custom_jvp_mode'
```

The generator records the loaded checkout revision and dirty state, installed
package version, experiments revision, generator/factory hashes, CPU model and
affinity, and JAX versions. A source checkout is recommended because a release
version alone cannot distinguish the historical implementations.

## Run

```bash
uv run python paper_results/secIVc_differentiation/code/generate_derivative_benchmark.py \
  --systems PCS --segment-counts 1 2 4 6 8 10 12 14 16 20 24 28 32 \
  --output paper_results/secIVc_differentiation/data/cpu_derivatives.json
```

On Linux, pin the process with `taskset -c 7` before `uv run`. Children inherit
that affinity. Use an otherwise idle CPU for publication measurements. Each
system/size/query pair runs in a separate process, limiting accumulated compiler
memory. Both modes compile before alternating timed blocks. Each sample averages
five synchronized calls; report the median of ten samples after three warmups.
Compilation is excluded and recorded separately. Raw samples and compiler
*temporary* allocation estimates are retained in JSON; they are not peak memory.
CSV contains the paired runtime summary. Successful pairs and failures are
checkpointed after each case. Failures (including timeouts/OOM) produce a nonzero
exit status. No silent skipping or resume: rerun to a new file or use `--force`.

Use `--systems PlanarPCS PCS GVS` to measure multiple continuum systems. The
shared registry also supports pendulum and articulated models; these scale by
link count. Adding a system factory to `paper_results/benchmark_common.py`
extends generator support without adding derivative code. Plot styles for new
families must be added explicitly.

### Model and query definitions

Factories are shared with the GPU batch benchmark, with the JAX backend forced:

- PCS: **all six strains active in every segment**, `nq = nv = 6N`.
- PlanarPCS: all three planar strains active, `nq = nv = 3N`.
- GVS: fixed joints, all six strains, zero-order basis, `nq = nv = 6N`.
- Identity actuation is checked numerically; no tendon model is used.
- Five Gauss points; each family's segment geometry/materials are unchanged from
  the shared factory. Increasing N increases total length; it does not refine a
  fixed-length rod. PCS segments are 0.1 m, PlanarPCS 0.12 m, GVS 0.25 m.
- FP64 CPU; zero control and default zero external force. Coordinates and
  velocities have seeded normal perturbations of standard deviation 1e-3.
  Both differentiation modes receive identical states and directions.

The five queries are `state_jvp` (normalized direction), `state_vjp` (normalized
cotangent), `state_jacfwd`, `state_jacrev`, and `rollout_gradient`. Jacobian
products return just the derivative, not the primal. The full Jacobian is
`d forward_dynamics / d state`. The rollout gradient differentiates the mean
squared final packed state with respect to the initial state and the sequence of
controls, using eight explicit Euler steps of 1e-4 s. Physical parameters stay
fixed. This is a controlled derivative microbenchmark, not the GPU benchmark's
one-second Tsit5 rollout, and not the historical PR's mixed-parameter rollout.

Every pair must have finite derivatives and pass elementwise agreement checks
(default rtol 1e-7, atol 1e-8) before it is saved. These checks compare two
implementations; they do not independently establish physical accuracy.

`custom` means optional analytical rules plus AD fallback. The script does not
assume that GVS or every other family has analytical forward dynamics. Until
those rules exist, its measurements are fallback-mode comparisons, not evidence
of analytical GVS speedup. The same script will exercise new hooks when added.

## Plot

```bash
uv run python paper_results/secIVc_differentiation/code/plot_computational_performance.py \
  --derivatives paper_results/secIVc_differentiation/data/cpu_derivatives.json \
  --systems pcs
```

When GVS measurements are available, pass `--systems pcs gvs`; the same panel
supports both. Multiple JSON files can follow `--derivatives`, provided their
settings, CPU, runtime versions, generator/factory hashes and segment grids
match, with no duplicate cases. Source revisions are retained in the figure
metadata, allowing newly added GVS hooks to be evaluated later. Rebenchmark PCS
at that revision for a contemporaneous paper comparison.

Outputs are `paper_results/final_outputs/computational_performance.{pdf,svg,png,json}`
at 180 x 70 mm. Compact legends explain the model/size encodings in panel A
and the query colors in panel B. When multiple derivative systems are included,
a second legend identifies their line styles. Plot titles and numerical
annotations are omitted. The caption also defines the encodings:
query colors stay fixed; PCS uses solid lines/circles, GVS dashed lines/squares,
and PlanarPCS dotted lines/triangles. The GPU panel reuses the canonical GPU plotter directly, preserving its
shaded size envelopes, model colors, size styles, and both legends. CPU speedup is the ratio of median AD to median
custom-mode runtime; one is parity. Panel B uses a linear segment-count axis and a logarithmic speedup axis.
Every measured size is marked, with sparse major ticks for readability. Lines
connect measurements, not fits.

The plotter rejects failed/incomplete grids, duplicate comparisons, nonfinite
samples, altered speedup values, and incompatible measurement settings. Use
`--output-dir /tmp/derivative-preview` for smoke figures. Do not commit local
smoke timings as publication measurements. The caption is a template: list only
the system families actually included, and specify hardware and revisions.
