//! Element-level finite element mathematics without allocation.
//!
//! This crate is the bottom layer of the `femto` finite element stack. It knows how to
//! integrate over one cell and what a boundary condition means, and nothing else: it owns no
//! mesh, stores no global matrix and contains no solver.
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
//!     C --> S[solvers in femto-solve]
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
//! The crate is `#![no_std]` and contains no `unsafe` code. Its only dependencies are
//! `temper-core` and `libm`. Without the `alloc` feature it never allocates; with it,
//! [`mesh::owned`] adds versions of the mesh routines that return `Vec`s, and everything
//! else still works in caller memory.
//!
//! # Examples
//!
//! The stiffness matrix of the Laplacian on the unit right triangle:
//!
//! ```
//! use femto_core::element::Tri3;
//! use femto_core::kernel::diffusion;
//!
//! let cell = Tri3::new([[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]])?;
//! let mut stiffness = [[0.0; 3]; 3];
//! diffusion::stiffness(&cell, 1.0, &mut stiffness);
//!
//! assert_eq!(stiffness[0], [1.0, -0.5, -0.5]);
//! assert_eq!(stiffness[1], [-0.5, 0.5, 0.0]);
//! # Ok::<(), femto_core::Error>(())
//! ```
//!
//! # Features
//!
//! - `serde`: `Serialize` and `Deserialize` for [`Error`].

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod boundary;
pub mod element;
mod error;
mod index;
pub mod kernel;
pub mod material;
pub mod mesh;
pub mod operator;
#[cfg(kani)]
mod proofs;
pub mod quadrature;
mod scalar;
#[cfg(test)]
mod testing;
mod vector;

pub use error::{Error, ensure_len};
pub use index::Index;
pub use scalar::Scalar;
