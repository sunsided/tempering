# 0008. Core owns no mesh container

Status: Accepted
Date: 2026-11-27

## Context

Every engine and every simulation already has its own mesh storage. A crate-owned mesh type
forces a conversion and, under `no_std` without `alloc`, an owned container is not even
possible.

## Decision

`femto-core` defines `MeshView`, a borrowed view over node coordinates and cell
connectivity with a choice of index type (`u16`, `u32`, `usize`). DOF numbering is fixed as
`node * K + component`. Mesh generation, I/O and adjacency utilities live outside the
element and solver layers and produce or consume plain slices.

## Consequences

- Callers keep their data layout; viewing it costs nothing.
- Utilities that need owned output (refinement, boundary extraction) are `alloc`-gated or
  write into caller buffers.
