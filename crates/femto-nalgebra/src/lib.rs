//! [`nalgebra`] adapter for the `femto` finite element stack.
//!
//! The kernels of `femto-core` read and write plain nested arrays, so that the core has no
//! linear algebra dependency. This crate converts those arrays to and from the statically
//! sized types of `nalgebra`, for callers who want to keep computing with them: eigenvalues
//! of an element stiffness, a rotation applied to a stress tensor, vertices that are
//! `Point3` everywhere else in the program.
//!
//! | `femto` | `nalgebra` | Functions |
//! |---|---|---|
//! | `[[S; C]; R]`, row by row | `SMatrix<S, R, C>` | [`matrix()`], [`rows`] |
//! | `[[[[S; D]; D]; N]; N]`, blocks `[a][b][i][j]` | `SMatrix<S, M, M>`, `M = N * D` | [`block_matrix`], [`blocks`] |
//! | `[[S; K]; N]`, one row per node | `SVector<S, M>`, `M = N * K` | [`nodal_vector`], [`nodal_values`] |
//! | `[[S; D]; N]`, vertices | `[Point<S, D>; N]` | [`points`], [`vertices`] |
//! | `[S; N]` | `SVector<S, N>` | `From` and `Into` of `nalgebra` |
//!
//! Nested arrays are stored row by row and `nalgebra` matrices column by column, so the
//! conversions copy and reorder. They are a handful of moves on the stack. Degrees of
//! freedom of a flattened element are numbered `node * components + component`, like the
//! global numbering of `femto`.
//!
//! The crate is `#![no_std]`, never allocates and contains no `unsafe` code. With the
//! `alloc` feature it additionally copies an assembled matrix into a `DMatrix`, see
//! [`dense`].
//!
//! # Compile-time sizes
//!
//! Stable Rust cannot express `N * D` in a type, so the flattened dimension `M` is a
//! parameter of its own. It is inferred from the type the result is assigned to, and a wrong
//! one is a compile error, not a run-time panic.
//!
//! # Examples
//!
//! The stiffness of a linear elastic triangle as a 6 x 6 matrix:
//!
//! ```
//! use femto_core::element::Tri3;
//! use femto_core::kernel::elasticity;
//! use femto_core::material::LinearIsotropic;
//! use femto_nalgebra::{block_matrix, vertices};
//! use nalgebra::{Point2, SMatrix, SVector};
//!
//! let corners = [Point2::new(0.0_f64, 0.0), Point2::new(1.0, 0.0), Point2::new(0.0, 1.0)];
//! let cell = Tri3::new(vertices(&corners))?;
//! let material = LinearIsotropic::from_young_poisson(1.0, 0.25)?;
//!
//! let mut local = [[[[0.0; 2]; 2]; 3]; 3];
//! elasticity::stiffness(&cell, &material, &mut local);
//! let stiffness: SMatrix<f64, 6, 6> = block_matrix(&local);
//!
//! // Symmetric, and a rigid translation along x costs no energy.
//! let translation = SVector::<f64, 6>::from([1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
//! assert!((stiffness - stiffness.transpose()).amax() < 1e-15);
//! assert!((stiffness * translation).amax() < 1e-15);
//! # Ok::<(), femto_core::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod block;
#[cfg(feature = "alloc")]
pub mod dense;
mod matrix;
mod point;

pub use block::{block_matrix, blocks, nodal_values, nodal_vector};
pub use matrix::{matrix, rows};
pub use nalgebra;
pub use point::{points, vertices};
