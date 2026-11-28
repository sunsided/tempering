# femto

[![crates.io](https://img.shields.io/crates/v/femto.svg)](https://crates.io/crates/femto)
[![docs.rs](https://img.shields.io/docsrs/femto)](https://docs.rs/femto)
[![CI](https://github.com/sunsided/tempering/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/tempering/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunsided/tempering/graph/badge.svg)](https://codecov.io/gh/sunsided/tempering)
[![MSRV](https://img.shields.io/crates/msrv/femto)](https://crates.io/crates/femto)
[![License](https://img.shields.io/crates/l/femto)](https://github.com/sunsided/tempering#license)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

Small finite elements for games, browsers and microcontrollers: element kernels, operators
and budgeted solvers. `#![no_std]`, allocation-free by default, no `unsafe`.

The crate owns no mesh and stores no global matrix. The caller passes node and cell slices;
`femto` integrates over cells, applies boundary conditions and solves with budgeted,
resumable CG, MINRES and GMRES. On top of that: hyperelastic dynamics on tetrahedra,
extended position-based dynamics and projective dynamics, each degrading gracefully under
a frame budget. Budgets and errors come from
[`tempering-core`](https://crates.io/crates/tempering-core), so `femto` solvers slice across
frames the same way the [`tempering`](https://crates.io/crates/tempering) annealer does.

## Usage

```toml
[dependencies]
femto = "0.1"
```

The stiffness matrix of one linear triangle for the diffusion operator:

```rust
use femto::element::Tri3;
use femto::kernel::diffusion;

let cell = Tri3::new([[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]])?;
let mut stiffness = [[0.0; 3]; 3];
diffusion::stiffness(&cell, 1.0, &mut stiffness);

assert_eq!(stiffness[0], [1.0, -0.5, -0.5]);
assert_eq!(stiffness[1], [-0.5, 0.5, 0.0]);
# Ok::<(), femto::Error>(())
```

## Features

| Feature | Enables |
|---|---|
| `alloc` | owned meshes and `Vec`-returning mesh routines in `mesh::owned` |
| `std` | standard-library integration; implies `alloc` |
| `serde` | checkpoints of solver and integrator state |
| `simd` | lane-parallel reductions, deterministic but rounded differently from the sequential reference |
| `gradient` | the `tempering_core::gradient` contracts for elastic bodies |
| `nalgebra` | element matrices, vertices and nodal vectors as `nalgebra` types |
| `glam` | `glam` vertex buffers as mesh nodes without copying |
| `faer` | sparse Cholesky and LU through `faer`; needs `std` |

## Minimum supported Rust version

Rust 1.85. Raising it is a minor-version change; see
[docs/msrv.md](https://github.com/sunsided/tempering/blob/main/docs/msrv.md).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/sunsided/tempering/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/sunsided/tempering/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

## Contributing

See [CONTRIBUTING.md](https://github.com/sunsided/tempering/blob/main/CONTRIBUTING.md). `femto` is developed in the
[tempering](https://github.com/sunsided/tempering) workspace together with its sibling crates.
