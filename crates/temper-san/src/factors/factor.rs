//! The terms of a factor-graph energy.

use core::ops::Mul;

use crate::Energy;

use crate::factors::View;

/// One local term of the energy: a function of a few variables.
///
/// `V` is the type of a variable's value. A problem with several kinds of terms uses an
/// `enum` over them as its factor type; no trait objects are needed.
///
/// # Contract
///
/// - [`energy`](Self::energy) reads only the variables listed in [`scope`](Self::scope).
///   The graph relies on this: it re-evaluates a factor only when a variable in its scope
///   changes. A factor that peeks at other variables makes the delta wrong, which the
///   contract checks of `crate::contract` will catch.
/// - `energy` is a pure function of the values it reads.
/// - `scope` never changes after the [`Incidence`](crate::factors::Incidence) was built.
pub trait Factor<V> {
    /// The scalar type of energies. All factors of a graph share it.
    type Energy: Energy;

    /// Returns the indices of the variables this factor depends on.
    ///
    /// Listing a variable twice is allowed and does not count the factor twice.
    fn scope(&self) -> &[usize];

    /// Returns the energy of this factor for the values in `values`.
    fn energy(&self, values: &View<'_, V>) -> Self::Energy;
}

impl<V, F: Factor<V> + ?Sized> Factor<V> for &F {
    type Energy = F::Energy;

    fn scope(&self) -> &[usize] {
        (**self).scope()
    }

    fn energy(&self, values: &View<'_, V>) -> Self::Energy {
        (**self).energy(values)
    }
}

/// A factor multiplied by a constant weight: the `w_f · E_f` of a weighted sum.
///
/// # Examples
///
/// ```
/// use temper_san::factors::{Factor, View, Weighted};
///
/// /// Costs the value of one variable.
/// struct Level(usize);
///
/// impl Factor<i32> for Level {
///     type Energy = i32;
///
///     fn scope(&self) -> &[usize] {
///         core::slice::from_ref(&self.0)
///     }
///
///     fn energy(&self, values: &View<'_, i32>) -> i32 {
///         values.get(self.0)
///     }
/// }
///
/// let heavy = Weighted::new(10, Level(1));
///
/// assert_eq!(heavy.energy(&View::of(&[3, 4])), 40);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Weighted<W, F> {
    /// The factor by which the energy of `factor` is multiplied.
    pub weight: W,
    /// The factor being weighted.
    pub factor: F,
}

impl<W, F> Weighted<W, F> {
    /// Creates a weighted factor.
    #[must_use]
    pub const fn new(weight: W, factor: F) -> Self {
        Self { weight, factor }
    }
}

impl<V, W, F> Factor<V> for Weighted<W, F>
where
    F: Factor<V>,
    W: Copy + Mul<F::Energy, Output = F::Energy>,
{
    type Energy = F::Energy;

    fn scope(&self) -> &[usize] {
        self.factor.scope()
    }

    fn energy(&self, values: &View<'_, V>) -> Self::Energy {
        self.weight * self.factor.energy(values)
    }
}
