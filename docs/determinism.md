# Float traces across platforms

`temper-san` ships two replay fixtures in `crates/temper-san/tests/fixtures`: an integer run
(`i64` energies, fixed-point temperature) and a float run (`f64` energies in thirds, so every
delta is rounded, cooled by `Geometric::between(15, 0.05, 256)`). The
[replay workflow](../.github/workflows/replay.yml) replays both with
`TEMPER_REPLAY_STRICT=1`, which compares every energy and temperature bit for bit, in debug
and release builds. It runs on pull requests that touch `crates/`, and nightly.

## Results

| Target | Runs on | Float trace |
|---|---|---|
| x86_64-unknown-linux-gnu | `ubuntu-latest` | bit-identical |
| x86_64-unknown-linux-gnu, `-C target-cpu=x86-64-v3` (FMA, AVX2) | `ubuntu-24.04` | bit-identical |
| aarch64-unknown-linux-gnu | `ubuntu-24.04-arm`, and qemu-user | bit-identical |
| x86_64-pc-windows-msvc | `windows-latest` | bit-identical |
| aarch64-pc-windows-msvc | `windows-11-arm` | bit-identical |
| aarch64-apple-darwin | `macos-latest` | bit-identical |
| x86_64-apple-darwin | `macos-15-intel` | bit-identical |
| armv7-unknown-linux-gnueabihf | qemu-user | bit-identical |
| riscv64gc-unknown-linux-gnu | qemu-user | bit-identical |
| powerpc64le-unknown-linux-gnu | qemu-user | bit-identical |
| s390x-unknown-linux-gnu (big-endian) | qemu-user | bit-identical |
| i686-unknown-linux-gnu (SSE2) | qemu-user | bit-identical |
| i586-unknown-linux-gnu (x87 only) | qemu-user | bit-identical in debug builds; **release builds make the same decisions with temperatures off by one ulp**, so the job checks the float trace within `1e-9` (the integer trace stays exact) |

The integer trace is bit-identical everywhere, i586 included.

## Why it holds

- `temper-san` takes `ln` and `exp` from the `libm` crate with default features off, so the
  same software implementation runs on every target; the platform's C library and any
  hardware transcendental instructions are never used.
- Everything else is `+ - * /` on `f64`, which IEEE 754 rounds exactly.
- Rust never contracts `a * b + c` into a fused multiply-add on its own, not even with
  `-C target-cpu=native`; only an explicit `mul_add` would. The FMA job and the aarch64,
  riscv64, ppc64le and s390x runs (all with FMA in hardware) confirm it.
- Byte order does not matter: the fixtures store bit patterns as numbers, not bytes.

## The x87 exception

`i586-unknown-linux-gnu` has no SSE2, so `f64` arithmetic runs on the x87 unit, which keeps
intermediates in 80-bit registers and rounds to 64 bits only when it spills to memory. In
release builds the geometric cooling (`T *= ratio`) then differs from the recorded value
in the last bit from step 5 on (`0x402ad65dfcd174b8` recorded, `…b9` on i586). Debug builds
store every intermediate and still match bit for bit.

The difference is far below anything that changes a decision, so the proposals and
acceptances match the fixture and the job runs with the default tolerance instead of
strictly. Bit-exact float replay on x87 is not supported; use integer energies there
(tier 3 in [ADR 0010](adr/0010-tiered-determinism.md)), or an SSE2 target such as `i686`.

## Not covered

- `wasm32-wasip1`: the `temper-san` integration test binary depends on proptest's `fork`
  feature, which does not build for WASI. WebAssembly `f64` is IEEE with no contraction,
  so it is expected to match; the browser demos are not checked against the fixture.
- Embedded float targets (`thumbv7em-none-eabihf`): built in CI but not run. The
  `embedded_fixed` example covers Cortex-M0 with integer energies.
