# 0009. Small dense kernels are internal; external math crates are adapters

Status: Accepted
Date: 2026-11-27

## Context

Element kernels need tiny fixed-size dense algebra (2x2 to 12x12). General math crates add
compile time and dependencies, and their versions churn faster than this project's API should.

## Decision

The small dense kernels are implemented internally on arrays (`[[[[S; D]; D]; N]; N]` element
blocks, own `Scalar` trait over `f32`/`f64` with `libm`). Interoperability with `nalgebra`,
`faer` and `glam` goes through optional adapter features or crates that convert at the
boundary; no core type is a type of an external math crate.

## Consequences

- The default build has no math dependency beyond `libm`.
- An adapter's major version bump touches only that adapter.
- Hot kernels can get an optional `simd` path while the scalar path stays the reference
  ([0010](0010-tiered-determinism.md)).
