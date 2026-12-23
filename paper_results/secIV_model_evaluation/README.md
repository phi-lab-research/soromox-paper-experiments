# Repeated evaluation of spatial PCS dynamics

The supplementary video measures two ways to accelerate the same model query.
A two-segment spatial PCS arm has twelve coordinates. At a prescribed nonzero
configuration and velocity we compute the inertia matrix, velocity bias and
gravity force in double precision. Each segment is 0.15 m long with a 0.01 m
radius.

## Results used in the video

[Recorded samples from drl-lambda-dual](data/pcs_dynamics_jit_and_cuda_graph_3975wx_rtx3090.json) use an
AMD Ryzen Threadripper PRO 3975WX and an NVIDIA GeForce RTX 3090. GPU 1 was
idle before the run. The table gives the median of 101 sample means and
the interquartile range in parentheses, in microseconds per evaluation.

| Execution | Baseline (μs) | Optimized (μs) | Ratio of medians |
| --- | ---: | ---: | ---: |
| JAX on CPU, eager call to JIT compiled call | 954.5 (946.3–967.7) | 73.1 (68.5–80.0) | 13.05× |
| Warp on GPU, two individual launches to one graph replay | 122.8 (122.5–128.5) | 81.1 (80.8–81.1) | 1.52× |

The two speedups have different baselines. Each compares a change in execution
on one device. The [initial measurements on drl-hpz2](data/pcs_dynamics_jit_and_cuda_graph_285k_rtx5090.json)
used a Core Ultra 9 285K and a shared RTX 5090 with substantial timing
variability. Both comparisons in the video use the measurements from
`drl-lambda-dual`. The diagrams illustrate dependencies
and launch order. Only the latency bars encode measured durations.

## Reproduction

Run on Linux with a CUDA GPU. The following command uses the package versions
recorded in the result. Select an available device with CUDA_VISIBLE_DEVICES.

```sh
cd paper_results/secIV_model_evaluation
CUDA_VISIBLE_DEVICES=1 uv run --no-project --python 3.12 \
  --with 'soromox[warp]==0.8.0' --with 'warp-lang==1.20.1' --with 'jax==0.12.2' \
  python code/benchmark_pcs_jit_and_cuda_graph.py data/pcs_dynamics_jit_and_cuda_graph_local.json
```

The script fixes JAX to CPU and uses Warp directly on the selected GPU.
The CPU baseline calls `robot.dynamics_terms` in eager mode with its normal
internal JAX operations. The optimized case applies `jax.jit` around this
whole query. The GPU cases use the same prepared local operator and chain
kernels with the same inputs, outputs and workspace resident on the device.
The graph captures exactly one evaluation.

Both paths warm up before timing. The script alternates which path runs
first. A CPU sample averages 10 calls and a GPU sample averages 200 calls.
Every call waits for completion, including stream synchronization on CUDA.
Wall time includes host dispatch. Model construction, compilation, capture,
host transfers and validation occur outside the timing loop. The same state
is reused to isolate evaluation time. The film illustrates how the query
can be reused with varying states.

For this input, both optimized paths matched their baselines exactly. The
largest absolute difference between JAX and Warp was 5.58 × 10⁻¹⁴ or less.
The script checks all three outputs and overwrites the CUDA outputs with
NaNs before replay to detect unwritten results.
