# 0010. Determinism guarantees are tiered and documented

Status: Accepted
Date: 2026-11-27

## Context

"Deterministic" means different things. Same seed and same machine is easy; bit-identical
results across architectures are not, because of floating-point contraction, `libm`
implementations, SIMD reduction order and thread scheduling.

## Decision

Three tiers, documented in the README and in the crates:

1. **Seed deterministic**: same algorithm, generator, seed and platform give the same run.
   Always guaranteed.
2. **Replay deterministic**: the same proposal and acceptance sequence under fixed
   floating-point rules. Guaranteed for the scalar paths with the shipped portable
   generators (`Xoshiro256PlusPlus`, `Xoshiro128PlusPlus`, `SplitMix64`) and `libm`.
3. **Bit deterministic across targets**: only for restricted modes, namely integer energies
   (every operation integer arithmetic) or floating-point energies whose arithmetic is
   exact.

Parallel execution is an executor over the sequential algorithm and must be bit-identical
to it (`advance_parallel` equals `advance`). Optional SIMD paths are a performance feature
and may change rounding; the scalar path remains the reference.

## Consequences

- Replay fixtures (`crates/temper-san/tests/fixtures/*.trace`) pin tier 2; the replay
  workflow replays them strictly on x86-64 and aarch64 Linux, Windows and macOS and on five
  emulated targets. The one known exception, x87-only i586, is listed in
  [docs/determinism.md](../determinism.md).
- `examples/embedded_fixed` pins tier 3 with digests on an emulated Cortex-M0.
