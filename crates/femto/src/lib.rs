//! Small finite elements for games, browsers and microcontrollers.
//!
//! The crate root holds the element-level mathematics: it knows how to integrate over one
//! cell and what a boundary condition means, owns no mesh and stores no global matrix. The
//! solvers and time integrators build on it in modules of their own:
//!
//! | Path | Contents |
//! |---|---|
//! | `femto::*` | scalars, quadrature, elements, materials, kernels, boundary masks, operator contracts |
//! | [`solve`] | CSR views, assembly, matrix-free operators, budgeted CG, MINRES and GMRES with Jacobi and IC(0) |
//! | [`dynamics`] | hyperelastic tetrahedra, Newton with line search, implicit Euler, Newmark, explicit schemes |
//! | [`xpbd`] | extended position-based dynamics with compliant constraints and ground contact |
//! | [`pd`] | projective dynamics: springs, as-rigid-as-possible tetrahedra and pins |
//! | `nalgebra`, `glam`, `faer` | adapters to those math crates, each behind the feature of the same name |
//!
//! ```mermaid
//! flowchart TD
//!     M[mesh: caller-owned node and cell slices] --> E[element: simplices, quads, hexes, quadratic cells]
//!     SH[element::shape: reference shape functions] --> E
//!     Q[quadrature] --> K
//!     E --> K[kernel: closed-form and integrated]
//!     MAT[material: LinearIsotropic] --> K
//!     K --> O[operator: LinearOperator, ResidualOperator, JacobianAction]
//!     B[boundary: DofMask] --> C[Constrained operator]
//!     O --> C
//!     C --> S[solvers in solve, dynamics, pd]
//! ```
//!
//! - [`Scalar`]: the floating-point type, `f32` or `f64`.
//! - [`quadrature`]: rules on the reference line, triangle, tetrahedron, square and cube.
//! - [`element`]: the affine cells [`Tri3`](element::Tri3) and [`Tet4`](element::Tet4),
//!   the isoparametric [`Line2`](element::Line2), [`Quad4`](element::Quad4),
//!   [`Quad8`](element::Quad8), [`Tri6`](element::Tri6), [`Hex8`](element::Hex8) and
//!   [`Tet10`](element::Tet10), and the boundary cells [`Edge2`](element::Edge2),
//!   [`Face3`](element::Face3), [`Edge3`](element::Edge3), [`Face4`](element::Face4) and
//!   [`Face6`](element::Face6).
//! - [`material`]: linear isotropic elasticity.
//! - [`mesh`]: [`MeshView`](mesh::MeshView), a borrowed view of caller-owned nodes and
//!   cells, plus adjacency, boundary extraction, uniform refinement and quadratic
//!   elevation into caller storage.
//! - [`kernel`]: element matrices and vectors, written into caller-provided arrays: closed
//!   forms for the linear simplices, quadrature-based ones in
//!   [`kernel::integrated`] for every element.
//! - [`boundary`]: the Dirichlet [`DofMask`](boundary::DofMask).
//! - [`operator`]: the operator contracts solvers work against, and the
//!   [`Constrained`](operator::Constrained) operator that applies a mask to any of them.
//!
//! The crate is `#![no_std]` and contains no `unsafe` code. Without optional features its
//! only dependencies are `tempering-core` and `libm`. Without the `alloc` feature it never
//! allocates; with it, [`mesh::owned`] adds versions of the mesh routines that return
//! `Vec`s, and everything else still works in caller memory.
//!
//! # Examples
//!
//! The stiffness matrix of the Laplacian on the unit right triangle:
//!
//! ```
//! use femto::element::Tri3;
//! use femto::kernel::diffusion;
//!
//! let cell = Tri3::new([[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]])?;
//! let mut stiffness = [[0.0; 3]; 3];
//! diffusion::stiffness(&cell, 1.0, &mut stiffness);
//!
//! assert_eq!(stiffness[0], [1.0, -0.5, -0.5]);
//! assert_eq!(stiffness[1], [-0.5, 0.5, 0.0]);
//! # Ok::<(), femto::Error>(())
//! ```
//!
//! # Features
//!
//! - `alloc`: [`mesh::owned`], and dense nalgebra copies of CSR matrices with `nalgebra`.
//! - `std`: standard-library integration; implies `alloc`.
//! - `serde`: `Serialize` and `Deserialize` for [`Error`] and checkpoints of solver and
//!   integrator state.
//! - `simd`: lane-parallel reductions in the solvers. Deterministic on every target, but
//!   rounded differently from the default sequential sums; see [`solve::vector`].
//! - `gradient`: the [`tempering_core::gradient`] contracts for elastic bodies, so they can be
//!   checked against finite differences and minimized with L-BFGS.
//! - `nalgebra`: element matrices, vertices and nodal vectors as nalgebra types.
//! - `glam`: game vertex buffers as mesh nodes without copying, small tensors as glam matrices.
//! - `faer`: assembled CSR matrices as faer sparse matrices with sparse Cholesky and LU.
//!   Needs the standard library and implies `std`.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod boundary;
pub mod dynamics;
pub mod element;
mod error;
#[cfg(feature = "faer")]
pub mod faer;
#[cfg(feature = "glam")]
pub mod glam;
mod index;
pub mod kernel;
pub mod material;
pub mod mesh;
#[cfg(feature = "nalgebra")]
pub mod nalgebra;
pub mod operator;
pub mod pd;
#[cfg(kani)]
mod proofs;
pub mod quadrature;
mod scalar;
pub mod solve;
#[cfg(test)]
mod testing;
mod vector;
pub mod xpbd;

pub use error::{Error, ensure_len};
pub use index::Index;
pub use scalar::Scalar;

/// Doctests for the code examples in README.md (not part of the API).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
