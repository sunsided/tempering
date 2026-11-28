//! [`glam`] adapter for the `femto` finite element stack.
//!
//! A game already holds its vertices as `Vec3` and its transforms as `Mat3`. `femto` wants
//! nodes as `[S; D]` and tensors as nested arrays stored row by row. This crate connects the
//! two without copying the vertex buffer:
//!
//! - [`as_arrays`], [`as_arrays_mut`] and [`from_arrays`] reinterpret a slice of vectors as
//!   a slice of coordinate arrays and back. [`mesh`] goes straight to a
//!   [`MeshView`](femto_core::mesh::MeshView).
//! - [`RowMajor`] converts the 2 x 2 and 3 x 3 tensors of `femto` (strain, stress,
//!   deformation gradient, rotation) to and from `glam` matrices, which are stored column by
//!   column.
//!
//! Both precisions are covered: `Vec2`, `Vec3`, `Mat2`, `Mat3` with `f32`, and `DVec2`,
//! `DVec3`, `DMat2`, `DMat3` with `f64`. `Vec3A` and `Mat3A` are padded to 16 bytes per
//! vector and cannot be viewed as `[f32; 3]`; convert them with `Vec3::from` first.
//!
//! The crate is `#![no_std]`, never allocates and contains no `unsafe` code of its own: the
//! slice views go through `bytemuck`, whose `Pod` guarantee `glam` provides for its types.
//!
//! # Examples
//!
//! The volume of a mesh whose nodes are a `Vec3` buffer:
//!
//! ```
//! use glam::Vec3;
//!
//! let positions = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE];
//! let tetrahedra = [[0_u16, 1, 2, 3], [1, 2, 3, 4]];
//!
//! let mesh = femto_glam::mesh(&positions, &tetrahedra)?;
//!
//! assert_eq!(mesh.node_count(), 5);
//! assert!((mesh.measure()? - 0.5).abs() < 1e-6);
//! # Ok::<(), femto_core::Error>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

mod coordinates;
mod tensor;

pub use coordinates::{Coordinates, as_arrays, as_arrays_mut, from_arrays, from_arrays_mut, mesh};
pub use glam;
pub use tensor::RowMajor;
