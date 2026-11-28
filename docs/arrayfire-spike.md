# Spike: batched QUBO energies on ArrayFire

Question: can parallel tempering or restarted annealing evaluate the energies of many
replicas at once, as one dense matrix product on ArrayFire, and where does that beat the
sparse CPU path of `tempering::qubo`?

The spike is the optional crate [`tempering-qubo-arrayfire`](../crates/tempering-qubo-arrayfire).
It computes, for a batch of `R` replicas stored as the columns of `X`,

- all local fields `H = B X + a`, which give every flip delta of every replica, and
- all energies `E = c + Σᵢ Xᵢ (aᵢ + ½ (B X)ᵢ)`,

behind one `BatchEnergy` trait with two backends: `Cpu` (sparse rows of
`tempering::qubo::Model`, one replica after the other) and `ArrayFire` (feature `arrayfire`,
dense `B` on the device, one `matmul` per batch, transfers included in every call). On
integer models with small coefficients both agree to the bit; the tests and the example
check that.

## Setup of the measurements

- Machine: cloud container, 4 vCPU Intel Xeon @ 2.1 GHz (Skylake, AVX-512), no GPU.
- ArrayFire 3.3.2 from Ubuntu 24.04 (`libarrayfire-cpu-dev`, `-unified-dev`, `-opencl3`),
  with OpenBLAS (pthreads). The Rust bindings are `arrayfire` 3.8.0.
- `cargo run --release -p tempering-qubo-arrayfire --features arrayfire --example break_even`,
  each value the mean over at least 300 ms. Raw output below.
- Columns, all in µs per replica, all for "every field and the energy of every replica":
  - `gather`: `QuboState::set_bits`, the full refresh of `tempering::qubo` (a row sum with a
    test per neighbor, for every variable).
  - `CPU`: the `Cpu` backend, which adds the row of every set variable to its neighbors.
    The same work without a branch per entry; 3 to 4 times faster than `gather`, so it is
    the baseline.
  - `AF`: the `ArrayFire` backend.
  - `sweep`: for scale, one sweep (n single-bit flip proposals) of an `Annealing` run,
    averaged hot to cold. This is what a sampler pays per replica per sweep; it keeps the
    fields current flip by flip and never needs a full evaluation.

## Results on ArrayFire's CPU backend

| model | n | pairs/var | sweep | CPU, R=1 | AF, R=1 | AF, R=128 | AF, R=2048 | break-even R |
|---|---|---|---|---|---|---|---|---|
| assignment 8×8 | 64 | 14 | 6.9 | 1.3 | 11.9 | 1.8 | 1.7 | never (0.96 at 2048) |
| assignment 16×16 | 256 | 30 | 28.6 | 9.0 | 27.4 | 6.7 | 7.4 | ~32 (1.4× after) |
| assignment 32×32 | 1024 | 62 | 139 | 61.5 | 91.6 | 29.6 | 31.8 | ~8 (2.2× after) |
| dense random | 1024 | 1023 | 1100 | 766 | 80.2 | 31.3 | 37.5 | 1 (26× at 128) |

With OpenBLAS pinned to one thread (`OPENBLAS_NUM_THREADS=1`), the dense model still wins
24×, and the 32×32 assignment breaks even at R ≈ 32 instead of 8: most of the gain is
dense, vectorized `f32` arithmetic against scalar sparse `i64` adds, not threads.

## Results on the OpenCL backend (pocl, on the same CPU)

Not a GPU, but the same code path a GPU takes: kernels, a device queue, copies. A call has
a fixed cost of about 0.45 ms. That puts the break-even far out: the 8×8, 16×16 and 32×32
assignments never break even up to R = 2048, and the dense 1024 model wins steadily
only from R ≈ 32 (4.5× at 512; R = 1 came out at 1.2×, R = 8 at 0.6×). On a real GPU the fixed cost is lower (tens of µs) and the matrix product
much faster, so these numbers are a floor for the overhead, not a GPU forecast.

## What it means

1. **The 8×8 assignment is too small.** Everything on the CPU path for one replica takes
   1.3 µs. No device call is that cheap, and the CPU backend of ArrayFire only reaches
   parity at thousands of replicas. Keep it on the CPU.
2. **Density decides, not size alone.** The assignment QUBO has 2(√n − 1) pairs per
   variable; a dense product pays for all n. At n = 1024 the assignment model is 6 % dense
   and ArrayFire wins about 2×; the fully coupled model wins 25×.
3. **A full evaluation is not what a sampler needs per step.** The incremental CPU path
   updates the fields with every accepted flip. Batched full evaluations pay off where a
   sampler does refresh everything: start states, resyncs, restarts, population
   annealing, checking a whole batch of candidates. For those, on models with hundreds of
   variables and more than about 5 % density, ArrayFire is worth it from a few dozen
   replicas.
4. **The bigger win would be a device-resident sampler.** On the dense 1024 model one
   batched evaluation (31 µs per replica) costs a thirtieth of a CPU sweep (1100 µs). A
   sweep on the device, with the states kept there and one rank-1 field update per
   variable for all replicas, does `n² R` work per sweep, like one product. That makes a
   GPU sweep of dense models plausible at well below the CPU cost; it is not measured
   here, and the kernel-launch cost per variable on a real GPU decides it.

## Limits of the spike

- No GPU here. The CUDA and OpenCL backends are the same code; numbers for a real GPU
  come from running the example there with `AF_BACKEND=cuda` or `opencl`.
- `f32` only. Energies are exact while partial sums stay below 2²⁴.
- The dense matrix needs `4 n²` bytes: 4 MB at n = 1024, 256 MB at n = 8192. Sparse
  device formats are a possible next step for big sparse models.
- ArrayFire 3.3.2 is what Ubuntu ships; the bindings target 3.8. Everything used here
  (`matmul`, broadcast `add` and `mul`, `sum`) exists in both.

## Building with the native library

The `arrayfire` feature links `libaf` from `$AF_PATH/lib` or `lib64`, `/usr/local/lib` or
`/usr/lib`; `AF_PATH` defaults to `/opt/arrayfire`. On Ubuntu:

```text
sudo apt-get install libarrayfire-unified-dev libarrayfire-cpu-dev
mkdir -p ~/arrayfire/lib && ln -s /usr/lib/x86_64-linux-gnu/libaf* ~/arrayfire/lib/
export AF_PATH=~/arrayfire LD_LIBRARY_PATH=~/arrayfire/lib
cargo clean -p arrayfire   # its build script does not watch AF_PATH
cargo run --release -p tempering-qubo-arrayfire --features arrayfire --example break_even
```

Without the library, `--all-features` still builds and the device tests, benchmark rows
and example column are skipped (the crate's build script sets `cfg(arrayfire_linked)` only
when `libaf` is there). CI does both: the usual jobs run without ArrayFire, and the
`arrayfire` job installs the CPU backend from Ubuntu and runs the device tests and the
example.

## Raw output, CPU backend

```text
ArrayFire: CPU backend, Unknown (CPU, GNU Compiler Collection(GCC/G++) 13.2.0, 0.0)

model (µs/replica)       R pairs/var     gather        CPU         AF  CPU/AF  faster
assignment 8x8       sweep: 6.90 µs per replica
assignment 8x8           1        14       1.32       1.31      11.88    0.11  CPU
assignment 8x8           8        14       3.48       1.19       2.81    0.42  CPU
assignment 8x8          32        14       5.67       1.24       2.03    0.61  CPU
assignment 8x8         128        14       6.24       1.45       1.78    0.82  CPU
assignment 8x8         512        14       6.06       1.60       1.72    0.93  CPU
assignment 8x8        1024        14       6.05       1.62       1.71    0.95  CPU
assignment 8x8        2048        14       6.05       1.62       1.69    0.96  CPU

assignment 16x16     sweep: 28.61 µs per replica
assignment 16x16         1        30      10.29       9.01      27.42    0.33  CPU
assignment 16x16         8        30      41.89       9.58      10.58    0.91  CPU
assignment 16x16        32        30      44.33       9.05       7.70    1.17  ArrayFire
assignment 16x16       128        30      42.56       9.55       6.74    1.42  ArrayFire
assignment 16x16       512        30      43.78       9.58       6.60    1.45  ArrayFire
assignment 16x16      1024        30      44.61       9.56       6.69    1.43  ArrayFire
assignment 16x16      2048        30      42.33       9.66       7.42    1.30  ArrayFire

assignment 32x32     sweep: 138.86 µs per replica
assignment 32x32         1        62     245.07      61.47      91.62    0.67  CPU
assignment 32x32         8        62     339.73      70.41      44.03    1.60  ArrayFire
assignment 32x32        32        62     289.53      66.48      33.71    1.97  ArrayFire
assignment 32x32       128        62     289.52      66.70      29.56    2.26  ArrayFire
assignment 32x32       512        62     290.14      67.48      28.52    2.37  ArrayFire
assignment 32x32      1024        62     291.11      67.24      30.94    2.17  ArrayFire
assignment 32x32      2048        62     291.29      67.94      31.83    2.13  ArrayFire

dense random 1024    sweep: 1099.88 µs per replica
dense random 1024        1      1023    1272.45     765.54      80.18    9.55  ArrayFire
dense random 1024        8      1023    1354.86     875.76      47.75   18.34  ArrayFire
dense random 1024       32      1023    1575.70     815.65      36.00   22.65  ArrayFire
dense random 1024      128      1023    1383.40     840.05      31.27   26.86  ArrayFire
dense random 1024      512      1023    1363.83     804.79      30.46   26.42  ArrayFire
dense random 1024     1024      1023    1368.05     799.96      30.91   25.88  ArrayFire
dense random 1024     2048      1023    1349.57     798.67      37.50   21.30  ArrayFire
```

## Raw output, OpenCL backend (pocl)

```text
ArrayFire: OPENCL backend, cpu-skylake-avx512-Intel(R)_Xeon(R) Processor @ 2.10GHz (OpenCL, Portable Computing Language, 3.0)

model (µs/replica)       R pairs/var     gather        CPU         AF  CPU/AF  faster
assignment 8x8       sweep: 6.53 µs per replica
assignment 8x8           1        14       1.59       1.20     438.71    0.00  CPU
assignment 8x8           8        14       3.21       1.15      79.33    0.01  CPU
assignment 8x8          32        14       5.75       1.21      20.65    0.06  CPU
assignment 8x8         128        14       6.08       1.48       9.08    0.16  CPU
assignment 8x8         512        14       6.08       1.77       7.34    0.24  CPU
assignment 8x8        1024        14       6.59       1.64       5.95    0.27  CPU
assignment 8x8        2048        14       6.18       1.67       3.59    0.47  CPU

assignment 16x16     sweep: 29.11 µs per replica
assignment 16x16         1        30      14.75       9.68     447.81    0.02  CPU
assignment 16x16         8        30      40.33       8.08     202.39    0.04  CPU
assignment 16x16        32        30      44.61       9.52      68.68    0.14  CPU
assignment 16x16       128        30      43.12      10.11      40.56    0.25  CPU
assignment 16x16       512        30      42.26       9.52      32.40    0.29  CPU
assignment 16x16      1024        30      43.67       9.61      16.69    0.58  CPU
assignment 16x16      2048        30      42.76      10.68      17.69    0.60  CPU

assignment 32x32     sweep: 134.45 µs per replica
assignment 32x32         1        62     243.57      59.43     634.03    0.09  CPU
assignment 32x32         8        62     301.32      69.87    1657.58    0.04  CPU
assignment 32x32        32        62     292.08      67.63     471.95    0.14  CPU
assignment 32x32       128        62     292.12      71.63     357.55    0.20  CPU
assignment 32x32       512        62     296.87      67.96     199.28    0.34  CPU
assignment 32x32      1024        62     290.15      67.94     198.68    0.34  CPU
assignment 32x32      2048        62     290.02      67.68     206.47    0.33  CPU

dense random 1024    sweep: 1197.20 µs per replica
dense random 1024        1      1023    1299.22     769.34     620.43    1.24  ArrayFire
dense random 1024        8      1023    1432.87     897.80    1566.20    0.57  CPU
dense random 1024       32      1023    1364.84     866.66     515.59    1.68  ArrayFire
dense random 1024      128      1023    1357.22     804.20     362.43    2.22  ArrayFire
dense random 1024      512      1023    1390.82     949.97     212.10    4.48  ArrayFire
dense random 1024     1024      1023    1422.93     844.16     204.66    4.12  ArrayFire
dense random 1024     2048      1023    1477.05     803.50     235.65    3.41  ArrayFire
```
