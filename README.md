# CUDA kernel exercises

Five classic GPU patterns, written in modern CUDA C++ (CCCL runtime: `cuda::launch`,
`cuda::device_buffer`, `cuda::std::span`, no raw `cudaMalloc`), each with a test bed
that checks your kernels on awkward sizes and benchmarks them against the GPU's
speed of light (SOL) and against CUB.

| # | exercise | level | file to edit |
|---|----------|-------|--------------|
| 01 | vector add `c = a + b` | easy | `exercises/01_vector_add/kernels.cu` |
| 02 | matrix transpose | medium | `exercises/02_transpose/kernels.cu` |
| 03 | reduction (sum) | medium | `exercises/03_reduction/kernels.cu` |
| 04 | histogram | medium | `exercises/04_histogram/kernels.cu` |
| 05 | inclusive scan (prefix sum) | hard | `exercises/05_scan/kernels.cu` |

## Build

Requirements: an NVIDIA GPU, CMake >= 3.24 and the CUDA Toolkit >= 13.2. With an
older toolkit (12.x), CMake downloads CCCL 3.2 from GitHub instead.

```bash
cmake -B build            # builds for the GPU of this machine
cmake --build build -j
```

No GPU on the machine where you build? Give the architecture: `-DCMAKE_CUDA_ARCHITECTURES=90`
(H100), `80` (A100), `89` (RTX 40xx), ...

## Run

```bash
./build/bin/vector_add            # check + benchmark every implementation
./build/bin/reduction --impl v2   # only some implementations (comma separated)
./build/bin/scan --check-only     # or --bench-only
./build/bin/histogram --skew 0.9  # 90% of the samples in one bin
```

Other options: `--n N` (problem size), `--rows R --cols C` (transpose), `--bins B` (histogram),
`--iters N`, `--warmup N`, `--no-ref`.

Example output:

```
Correctness (17 cases, each run twice):
  [ref] cub Reduce::Sum          PASS
  naive                          PASS

Benchmark: n=134217728, 536.87 MB moved, median of 20 runs (L2 flushed)
  impl                             time(us)       GB/s     %SOL  %memcpy   vs ref  check
  [SOL] DRAM roofline                 160.1       3352     100%
  [ref] cub Reduce::Sum               188.6       2846      85%      97%    1.00x  ok
  naive                              1013.5        530      16%      18%    0.19x  ok
```

* **%SOL**: achieved bandwidth / theoretical DRAM bandwidth. All five kernels are memory bound.
* **%memcpy**: compared to a device-to-device copy, the practical ceiling (~90% of SOL).
* **vs ref**: speed relative to CUB (or to a plain memcpy for the transpose).

## Where to start

1. Read `common/harness.cuh` top part (the `Context`) and then the naive version in
   `exercises/01_vector_add/kernels.cu`.
2. Write a new version in the same file and register it:

```cpp
void reduce_v1(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  auto config = cuda::distribute<256>(int(in.size()));
  cuda::launch(ctx.stream, config, my_kernel{}, in, out);   // buffers become spans in the kernel
}
REGISTER_REDUCE("v1", reduce_v1);
```

3. Rebuild and run: every registered version is checked and benchmarked side by side.
   Keep your old versions to see your progress. You can also add new `.cu` files to the
   exercise folder (re-run `cmake -B build` once so they are picked up).

The `problem.cuh` of each exercise states exactly what must be computed.

## What the test bed checks

* Many sizes: 1, 2, 31, 33, 257, 1025, 10 000 019, non-square and 1xN matrices, 1 bin,
  out-of-range samples, all samples in one bin...
* Outputs are filled with garbage before each call: you must write (or zero) all of it.
* Each case is run **twice**, and the result is checked again after the benchmark loop:
  this catches scratch buffers that are not re-initialised between calls.
* Reductions and scans use small integers as data, so results must be **bit-exact**
  in any summation order.

## Scratch pad

For multi-pass algorithms (block partial sums, look-back flags, per-block histograms):

```cpp
auto& partials = ctx.scratch<float>(num_blocks);      // slot 0
auto& flags    = ctx.scratch<unsigned>(num_blocks, 1); // slot 1
cuda::fill_bytes(ctx.stream, flags, 0);                // YOU re-initialise it
```

It is allocated once and kept between calls and benchmark iterations (it is reallocated
only if you ask for another size). It starts filled with `0xFF` bytes and is never
cleared for you.

## Debugging

```bash
compute-sanitizer ./build/bin/transpose --check-only --impl v1   # out-of-bounds accesses
cmake -B build -DCMAKE_BUILD_TYPE=Debug                          # host debug build
ncu --set full -k regex:reduce ./build/bin/reduction --bench-only --iters 1 --warmup 0
```
