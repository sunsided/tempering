//! The constant matrix of the global step, applied without being formed.

use femto_core::operator::LinearOperator;
use femto_core::{Error, Scalar, ensure_len};
use femto_solve::Diagonal;

use crate::Constraints;

/// `L = M / h^2 + sum_i w_i S_i^T A_i^T A_i S_i`, per coordinate.
///
/// The matrix depends on the masses, the time step and the constraint weights only, not on
/// the positions: projective dynamics trades the changing Hessian of Newton's method for
/// this fixed one. It is symmetric positive definite whenever every mass is positive, and
/// it acts on one coordinate of all nodes at a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SystemMatrix<'a, S> {
    /// Node masses, in kilograms. Positive.
    pub(crate) masses: &'a [S],
    /// `1 / h^2`.
    pub(crate) inverse_h_squared: S,
    /// The constraints.
    pub(crate) constraints: Constraints<'a, S>,
}

impl<S: Scalar> LinearOperator<S> for SystemMatrix<'_, S> {
    fn dim(&self) -> usize {
        self.masses.len()
    }

    fn apply(&self, x: &[S], out: &mut [S], _scratch: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), x.len())?;
        ensure_len(self.dim(), out.len())?;

        for ((entry, &value), &mass) in out.iter_mut().zip(x).zip(self.masses) {
            *entry = mass * self.inverse_h_squared * value;
        }

        for spring in self.constraints.springs {
            let [a, b] = spring.nodes;
            let stretch = spring.weight * (x[b] - x[a]);

            out[b] += stretch;
            out[a] -= stretch;
        }

        for strain in self.constraints.strains {
            let f: [S; 3] = core::array::from_fn(|j| {
                strain
                    .nodes
                    .iter()
                    .zip(&strain.coefficients)
                    .fold(S::ZERO, |sum, (&node, c)| sum + c[j] * x[node])
            });

            for (&node, c) in strain.nodes.iter().zip(&strain.coefficients) {
                out[node] += strain.weight * (c[0] * f[0] + c[1] * f[1] + c[2] * f[2]);
            }
        }

        for pin in self.constraints.pins {
            out[pin.node] += pin.weight * x[pin.node];
        }

        Ok(())
    }
}

impl<S: Scalar> Diagonal<S> for SystemMatrix<'_, S> {
    fn diagonal(&self, out: &mut [S]) -> Result<(), Error> {
        ensure_len(self.dim(), out.len())?;

        for (entry, &mass) in out.iter_mut().zip(self.masses) {
            *entry = mass * self.inverse_h_squared;
        }

        for spring in self.constraints.springs {
            out[spring.nodes[0]] += spring.weight;
            out[spring.nodes[1]] += spring.weight;
        }

        for strain in self.constraints.strains {
            for (&node, c) in strain.nodes.iter().zip(&strain.coefficients) {
                out[node] += strain.weight * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            }
        }

        for pin in self.constraints.pins {
            out[pin.node] += pin.weight;
        }

        Ok(())
    }
}
