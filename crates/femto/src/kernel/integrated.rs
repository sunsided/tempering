//! Quadrature-based kernels for every [`Element`](crate::element::Element).
//!
//! These are the general counterparts of the closed-form kernels in the parent module.
//! They integrate with the rules each element names
//! ([`Element::stiffness_rule`](crate::element::Element::stiffness_rule) and
//! [`Element::mass_rule`](crate::element::Element::mass_rule)), so they serve the
//! quadrilaterals, hexahedra and quadratic cells as well as [`Tri3`](crate::element::Tri3)
//! and [`Tet4`](crate::element::Tet4), for which they agree with the closed forms to
//! rounding.
//!
//! | Module | Weak form | Cells |
//! |---|---|---|
//! | [`diffusion`] | `k * grad(v) . grad(u)` | [`Element`](crate::element::Element) |
//! | [`elasticity`] | `eps(v) : C : eps(u)` | [`Element`](crate::element::Element) |
//! | [`mass`] | `rho * v * u` | [`Element`](crate::element::Element) |
//! | [`load`] | `v * f` | [`Integrable`](crate::element::Integrable), volume and boundary |
//!
//! Every function returns [`Error::InvertedElement`](crate::Error::InvertedElement) if the
//! cell's map folds over at a quadrature point; `out` is unspecified then. The array
//! layouts are those of the [parent module](super).

pub mod diffusion;
pub mod elasticity;
pub mod load;
pub mod mass;
