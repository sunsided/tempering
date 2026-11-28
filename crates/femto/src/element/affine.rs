//! The quadrature contracts for the affine cells, whose geometry is constant.
//!
//! Gradients and the measure density of an affine cell do not depend on the point, so
//! these implementations return cached values. They let the quadrature-based kernels and
//! the mesh operators of `femto::solve` treat [`Tri3`] and [`Tet4`] like any other element.

use super::integration::{Element, ElementNodes, Evaluation, Integrable};
use super::shape::{self, Shape};
use super::{AffineCell, Edge2, Face3, LinearSimplex, Orientation, Tet4, Tri3, shape_functions};
use crate::{Error, Scalar};

/// Implements [`Integrable`] for an affine cell from its [`AffineCell`] implementation.
macro_rules! affine_integrable {
    ($cell:ident, $d:literal, $r:literal, $n:literal) => {
        impl<S: Scalar> Integrable<S, $d, $r, $n> for $cell<S> {
            fn nodes(&self) -> &[[S; $d]; $n] {
                AffineCell::vertices(self)
            }

            fn shape(&self, xi: [S; $r]) -> [S; $n] {
                shape_functions(xi)
            }

            fn density(&self, _xi: [S; $r]) -> Result<S, Error> {
                Ok(AffineCell::measure(self))
            }
        }
    };
}

/// Implements [`Element`] and [`ElementNodes`] for a linear simplex.
macro_rules! affine_element {
    ($cell:ident, $family:ty, $d:literal, $n:literal) => {
        affine_integrable!($cell, $d, $d, $n);

        impl<S: Scalar> Element<S, $d, $n> for $cell<S> {
            type StiffnessRule = <$family as Shape<$d, $n>>::StiffnessRule<S>;
            type MassRule = <$family as Shape<$d, $n>>::MassRule<S>;

            fn stiffness_rule() -> Self::StiffnessRule {
                <$family as Shape<$d, $n>>::stiffness_rule()
            }

            fn mass_rule() -> Self::MassRule {
                <$family as Shape<$d, $n>>::mass_rule()
            }

            fn orientation(&self) -> Orientation {
                LinearSimplex::orientation(self)
            }

            fn evaluate(&self, xi: [S; $d]) -> Result<Evaluation<S, $d, $n>, Error> {
                Ok(Evaluation {
                    shape: shape_functions(xi),
                    gradients: *LinearSimplex::gradients(self),
                    density: AffineCell::measure(self),
                })
            }

            fn volume(&self) -> Result<S, Error> {
                Ok(AffineCell::measure(self))
            }
        }

        impl<S: Scalar> ElementNodes<S, $d, $n> for [[S; $d]; $n] {
            type Element = $cell<S>;

            fn into_element(self) -> Result<$cell<S>, Error> {
                $cell::new(self)
            }
        }
    };
}

affine_element!(Tri3, shape::Tri3, 2, 3);
affine_element!(Tet4, shape::Tet4, 3, 4);
affine_integrable!(Edge2, 2, 1, 2);
affine_integrable!(Face3, 3, 2, 3);
