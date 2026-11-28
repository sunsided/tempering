# 0002. Core is `no_std` and allocation-free by default

Status: Accepted
Date: 2026-11-27

## Context

Targets range from desktop games to a Cortex-M0 without an allocator. Allocation in a hot
loop is also a latency hazard on desktop: a frame-budgeted solver should not touch the heap.

## Decision

Every library crate is `#![no_std]`. The default feature set is empty and builds without
`alloc`: no `Vec`, `Box`, `Arc`, `String`, `HashMap`, system time or threads. Error types
carry no strings. Buffers are caller-provided slices or arrays (`Workspace`,
`tempering_core::scratch`). `alloc` and `std` are opt-in features that add convenience, such
as owned workspaces or the threaded `advance_parallel`, never required functionality.

## Consequences

- CI builds every library for `thumbv6m-none-eabi`, `thumbv7em-none-eabihf` and
  `wasm32-unknown-unknown`, and `examples/embedded_fixed` checks the firmware ELF for
  allocator, formatting and panic symbols, then runs it in QEMU.
- APIs take `scratch: &mut [S]` with a `scratch_len()` query instead of allocating, which is
  more verbose to call.
- Tests that assert "no allocation" use a counting global allocator in test binaries only.
