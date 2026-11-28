# 0011. Bevy, WGPU and WASM integration never enter core crates

Status: Accepted
Date: 2026-11-27

## Context

Engine crates are large, release often and pull in their own math and ECS types. A core
crate that depends on one inherits its MSRV, its compile time and its release cadence.

## Decision

Engine and platform integration lives in separate crates (`tempering-bevy`, a future WGPU
backend) or in examples and demos (WASM browser demos). Core crates have no feature that
pulls in an engine.

## Consequences

- The core crates keep their MSRV and `no_std` story regardless of engine versions.
- Integration crates may need `std`, `alloc` and a newer compiler; they say so themselves.
