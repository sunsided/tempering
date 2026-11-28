//! Compliant constraints, groups of them, and the projection step of XPBD.
//!
//! A constraint is a scalar function `C(x)` of the positions of `N` particles that should
//! be zero (an equality) or non-negative (an inequality, see
//! [`Constraint::is_unilateral`]). Its *compliance* `alpha` is the inverse of its
//! stiffness: the constraint stores the potential energy `C^2 / (2 alpha)`, and zero
//! compliance makes it rigid.
//!
//! XPBD (Macklin, Müller and Chentanez 2016) projects one constraint at a time with a
//! Lagrange multiplier `lambda` that accumulates over the iterations of a substep:
//!
//! ```text
//! alpha~  = alpha / h^2
//! dlambda = (-C - alpha~ lambda) / (sum_i w_i |grad_i C|^2 + alpha~)
//! x_i    += w_i grad_i C dlambda
//! ```
//!
//! The multiplier is what makes the stiffness independent of the iteration count and the
//! substep length, unlike plain PBD.
//!
//! # Built-in constraints
//!
//! | Type | Particles | `C` | Use |
//! |---|---|---|---|
//! | [`Distance`] | 2 | `‖x1 - x0‖ - rest` | ropes, cloth stretch, shear and bending |
//! | [`Volume`] | 4 | `6 (V - V_rest)` | soft bodies |
//! | [`Attachment`] | 1 | `‖x - target‖` | pins and handles |
//!
//! Further constraints implement [`Constraint`] and go into a [`Group`] like these.

mod attachment;
mod distance;
#[cfg(test)]
mod tests;
mod volume;

pub use attachment::Attachment;
pub use distance::Distance;
pub use volume::Volume;

use crate::{Error, Scalar, ensure_len};

use crate::xpbd::Vec3;
use crate::xpbd::vector::{add, dot, scale};

/// A scalar constraint on the positions of `N` particles.
pub trait Constraint<S, const N: usize> {
    /// Indices of the particles the constraint acts on.
    fn particles(&self) -> [usize; N];

    /// Compliance, the inverse stiffness, in units of `C` squared per joule. Zero is rigid.
    fn compliance(&self) -> S;

    /// Returns `C` and its gradient with respect to each particle position at `positions`,
    /// or `None` where the gradient is undefined (two coincident particles of a distance
    /// constraint), in which case the constraint is skipped for this iteration.
    fn evaluate(&self, positions: &[Vec3<S>; N]) -> Option<(S, [Vec3<S>; N])>;

    /// `true` for an inequality `C >= 0` that is only enforced while it is violated, such
    /// as a maximum length. `false` (the default) for an equality `C = 0`.
    fn is_unilateral(&self) -> bool {
        false
    }
}

/// A slice of constraints of one type with their Lagrange multipliers.
///
/// The multipliers are caller-provided memory, one per constraint, reset by the solver at
/// the start of every substep. `N` is the number of particles per constraint and is
/// inferred from `C`.
#[derive(Debug)]
pub struct Group<'a, S, C, const N: usize> {
    /// The constraints.
    constraints: &'a [C],
    /// One multiplier per constraint.
    lambdas: &'a mut [S],
}

impl<'a, S, C: Constraint<S, N>, const N: usize> Group<'a, S, C, N> {
    /// Pairs constraints with storage for their multipliers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `lambdas` does not have one entry per
    /// constraint.
    pub const fn new(constraints: &'a [C], lambdas: &'a mut [S]) -> Result<Self, Error> {
        if let Err(error) = ensure_len(constraints.len(), lambdas.len()) {
            return Err(error);
        }

        Ok(Self {
            constraints,
            lambdas,
        })
    }

    /// The multipliers of the last substep, one per constraint. `lambda / h^2` is the
    /// constraint force magnitude, for example the tension of a rope segment.
    #[must_use]
    pub const fn lambdas(&self) -> &[S] {
        self.lambdas
    }
}

/// Everything the solver needs from a collection of constraints.
///
/// Implemented for a [`Group`] and for tuples of up to six things that implement it, so a
/// scene combines constraint types as `(stretch, bending, volumes)` without dynamic
/// dispatch.
pub trait ConstraintSet<S> {
    /// Number of constraints.
    fn len(&self) -> usize;

    /// Returns `true` if the set holds no constraint.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Checks that every particle index is below `particles`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] for an index out of range and a wrapped
    /// [`InvalidParameter`](tempering_core::Error::InvalidParameter) for a negative or
    /// non-finite compliance.
    fn validate(&self, particles: usize) -> Result<(), Error>;

    /// Sets every multiplier to zero, at the start of a substep.
    fn reset(&mut self);

    /// Projects every constraint once, in order, with `alpha~ = alpha / h_squared`.
    ///
    /// `positions` is updated in place; `inverse_masses` has one entry per position.
    fn project(&mut self, positions: &mut [Vec3<S>], inverse_masses: &[S], h_squared: S);

    /// The elastic energy `sum C^2 / (2 alpha)` over the compliant constraints at
    /// `positions`, in joules. Rigid constraints and satisfied inequalities contribute
    /// nothing.
    fn potential(&self, positions: &[Vec3<S>]) -> S;
}

impl<S: Scalar, C: Constraint<S, N>, const N: usize> ConstraintSet<S> for Group<'_, S, C, N> {
    fn len(&self) -> usize {
        self.constraints.len()
    }

    fn validate(&self, particles: usize) -> Result<(), Error> {
        for constraint in self.constraints {
            if constraint
                .particles()
                .iter()
                .any(|&index| index >= particles)
            {
                return Err(Error::InvalidStructure);
            }

            let compliance = constraint.compliance();

            if !(compliance.is_finite() && compliance >= S::ZERO) {
                return Err(Error::Core(tempering_core::Error::InvalidParameter));
            }
        }

        Ok(())
    }

    fn reset(&mut self) {
        self.lambdas.fill(S::ZERO);
    }

    fn project(&mut self, positions: &mut [Vec3<S>], inverse_masses: &[S], h_squared: S) {
        for (constraint, lambda) in self.constraints.iter().zip(self.lambdas.iter_mut()) {
            project_one(constraint, lambda, positions, inverse_masses, h_squared);
        }
    }

    fn potential(&self, positions: &[Vec3<S>]) -> S {
        self.constraints.iter().fold(S::ZERO, |sum, constraint| {
            sum + stored_energy(constraint, positions)
        })
    }
}

/// Gathers the positions a constraint acts on.
fn gather<S: Copy, const N: usize>(positions: &[Vec3<S>], particles: [usize; N]) -> [Vec3<S>; N] {
    particles.map(|index| positions[index])
}

/// Projects one constraint and updates its multiplier.
fn project_one<S: Scalar, C: Constraint<S, N>, const N: usize>(
    constraint: &C,
    lambda: &mut S,
    positions: &mut [Vec3<S>],
    inverse_masses: &[S],
    h_squared: S,
) {
    let particles = constraint.particles();
    let Some((value, gradients)) = constraint.evaluate(&gather(positions, particles)) else {
        return;
    };

    if constraint.is_unilateral() && value >= S::ZERO {
        return;
    }

    let alpha = constraint.compliance() / h_squared;
    let weight = particles
        .iter()
        .zip(&gradients)
        .fold(S::ZERO, |sum, (&index, &g)| {
            sum + inverse_masses[index] * dot(g, g)
        });
    let denominator = weight + alpha;

    if denominator <= S::ZERO {
        return;
    }

    let delta = (-value - alpha * *lambda) / denominator;
    *lambda += delta;

    for (&index, &g) in particles.iter().zip(&gradients) {
        positions[index] = add(positions[index], scale(g, inverse_masses[index] * delta));
    }
}

/// The energy `C^2 / (2 alpha)` one compliant constraint stores at `positions`.
fn stored_energy<S: Scalar, C: Constraint<S, N>, const N: usize>(
    constraint: &C,
    positions: &[Vec3<S>],
) -> S {
    let compliance = constraint.compliance();

    if compliance <= S::ZERO {
        return S::ZERO;
    }

    let Some((value, _)) = constraint.evaluate(&gather(positions, constraint.particles())) else {
        return S::ZERO;
    };

    if constraint.is_unilateral() && value >= S::ZERO {
        return S::ZERO;
    }

    value * value / (compliance + compliance)
}

/// Implements [`ConstraintSet`] for a tuple by forwarding to every element in order.
macro_rules! tuple_set {
    ($($name:ident),+) => {
        impl<S: Scalar, $($name: ConstraintSet<S>),+> ConstraintSet<S> for ($($name,)+) {
            fn len(&self) -> usize {
                #[expect(non_snake_case, reason = "the bindings reuse the type parameter names")]
                let ($($name,)+) = self;

                0 $(+ $name.len())+
            }

            fn validate(&self, particles: usize) -> Result<(), Error> {
                #[expect(non_snake_case, reason = "the bindings reuse the type parameter names")]
                let ($($name,)+) = self;
                $($name.validate(particles)?;)+

                Ok(())
            }

            fn reset(&mut self) {
                #[expect(non_snake_case, reason = "the bindings reuse the type parameter names")]
                let ($($name,)+) = self;
                $($name.reset();)+
            }

            fn project(&mut self, positions: &mut [Vec3<S>], inverse_masses: &[S], h_squared: S) {
                #[expect(non_snake_case, reason = "the bindings reuse the type parameter names")]
                let ($($name,)+) = self;
                $($name.project(positions, inverse_masses, h_squared);)+
            }

            fn potential(&self, positions: &[Vec3<S>]) -> S {
                #[expect(non_snake_case, reason = "the bindings reuse the type parameter names")]
                let ($($name,)+) = self;

                S::ZERO $(+ $name.potential(positions))+
            }
        }
    };
}

tuple_set!(A);
tuple_set!(A, B);
tuple_set!(A, B, C);
tuple_set!(A, B, C, D);
tuple_set!(A, B, C, D, E);
tuple_set!(A, B, C, D, E, F);
