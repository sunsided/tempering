//! Element-level finite element mathematics without allocation.
//!
//! This crate is the bottom layer of the `femto` finite element stack. It knows how to
//! integrate over one cell and what a boundary condition means, and nothing else: it owns no
//! mesh, stores no global matrix and contains no solver.
//!
//! ```mermaid
//! flowchart TD
//!     M[mesh: caller-owned node and cell slices] --> E[element: Tri3, Tet4, Edge2, Face3]
//!     Q[quadrature] --> K
//!     E --> K[kernel: diffusion, elasticity, load, mass]
//!     MAT[material: LinearIsotropic] --> K
//!     K --> O[operator: LinearOperator, ResidualOperator, JacobianAction]
//!     B[boundary: DofMask] --> C[Constrained operator]
//!     O --> C
//!     C --> S[solvers in femto-solve]
//! ```
//!
//! - [`Scalar`]: the floating-point type, `f32` or `f64`.
//! - [`quadrature`]: rules on the reference line, triangle and tetrahedron.
//! - [`element`]: the affine cells [`Tri3`](element::Tri3), [`Tet4`](element::Tet4),
//!   [`Edge2`](element::Edge2) and [`Face3`](element::Face3).
//! - [`material`]: linear isotropic elasticity.
//! - [`mesh`]: [`MeshView`](mesh::MeshView), a borrowed view of caller-owned nodes and cells.
//! - [`kernel`]: element matrices and vectors, written into caller-provided arrays.
//! - [`boundary`]: the Dirichlet [`DofMask`](boundary::DofMask).
//! - [`operator`]: the operator contracts solvers work against, and the
//!   [`Constrained`](operator::Constrained) operator that applies a mask to any of them.
//!
//! The crate is `#![no_std]`, never allocates and contains no `unsafe` code. Its only
//! dependencies are `temper-core` and `libm`.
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

pub mod boundary;
pub mod element;
mod error;
mod index;
pub mod kernel;
pub mod material;
pub mod mesh;
pub mod operator;
pub mod quadrature;
mod scalar;
#[cfg(test)]
mod testing;
mod vector;

pub use error::{Error, ensure_len};
pub use index::Index;
pub use scalar::Scalar;
