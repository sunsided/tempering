//! Element matrices and vectors for the supported weak forms.
//!
//! Every kernel takes one cell and writes into a fixed-size array owned by the caller. The
//! arrays are overwritten, never accumulated into; scattering element contributions to a
//! global vector or matrix is the caller's job (or that of `femto::solve`).
//!
//! | Module | Weak form | Cells |
//! |---|---|---|
//! | [`diffusion`] | `k * grad(v) . grad(u)`: heat conduction, Poisson | [`LinearSimplex`] |
//! | [`elasticity`] | `eps(v) : C : eps(u)`: linear elasticity | [`LinearSimplex`] |
//! | [`load`] | `v * f`: sources, body forces, boundary fluxes and tractions | [`AffineCell`] |
//! | [`mass`] | `rho * v * u`: inertia and reaction terms | [`AffineCell`] |
//! | [`integrated`] | all of the above, by quadrature | every [`Element`] |
//!
//! # Layout of vector-valued quantities
//!
//! Nodal vectors are `[[S; D]; N]`: one `D`-vector per node. Element matrices for
//! vector-valued problems are `[[[[S; D]; D]; N]; N]`, indexed `[a][b][i][j]`: the force on
//! node `a` along axis `i` per unit displacement of node `b` along axis `j`.
//!
//! [`LinearSimplex`]: crate::element::LinearSimplex
//! [`AffineCell`]: crate::element::AffineCell
//! [`Element`]: crate::element::Element

pub mod diffusion;
pub mod elasticity;
pub mod integrated;
pub mod load;
pub mod mass;
