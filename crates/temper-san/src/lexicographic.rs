//! Lexicographic energies: several objectives in strict order of priority.

use core::ops::Sub;

use rand_core::Rng;

use crate::{Energy, Error};

/// An energy of `N` levels compared in strict order of priority, level zero first.
///
/// This is how hard and soft constraints are expressed without penalty weights. Put the
/// number of violated hard constraints in level zero and the cost to minimize in level one:
/// a state with fewer violations is then better whatever its cost, and the best state the
/// annealer tracks is the lexicographic minimum. No weight has to be large enough to
/// dominate every possible cost, and the levels do not share one floating-point mantissa.
///
/// `S` is the scalar of every level: `f32`, `f64`, `i32` or `i64`. The wrapped array is
/// public; a problem maintains its levels however it likes and wraps them on the way out.
///
/// # How a move is decided
///
/// Each level has its own temperature, so the schedule produces an array `[T; N]`. An array
/// of schedules is such a schedule, see [`Schedule`](crate::Schedule).
///
/// The decision is made by the **first level the move changes**, with that level's energy
/// change and that level's temperature, by the rule of the scalar type:
///
/// ```text
/// delta = [0, 0, +3, -250]   →   decided by level 2: accept with min(1, exp(-3 / T[2]))
/// ```
///
/// Lower levels have no say once a higher one changes, which is exactly what lexicographic
/// order means. A move that changes no level is decided at the last level, as a scalar
/// move with an energy change of zero at that level's temperature. Typical setups:
///
/// - Hard levels at a temperature of zero and the last level annealed: violations can only
///   go down, the cost is annealed among states with equal violations.
/// - Every level annealed, each on the scale of its own unit: violations may temporarily
///   rise early in the run, which often helps to escape a crowded feasible region.
///
/// This rule is the strict-priority limit of a weighted sum. It is a heuristic for
/// optimization and, unlike scalar Metropolis acceptance, not a sampler of a Boltzmann
/// distribution over a combined energy.
///
/// # Examples
///
/// ```
/// use temper_san::Lexicographic;
///
/// let feasible_but_costly = Lexicographic([0, 9_000]);
/// let cheap_but_infeasible = Lexicographic([1, 12]);
///
/// assert!(feasible_but_costly < cheap_but_infeasible);
/// assert_eq!((cheap_but_infeasible - feasible_but_costly).0, [1, -8_988]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        transparent,
        bound(
            serialize = "S: serde::Serialize",
            deserialize = "S: serde::Deserialize<'de>"
        )
    )
)]
pub struct Lexicographic<S, const N: usize>(
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_array"))] pub [S; N],
);

impl<S, const N: usize> Lexicographic<S, N> {
    /// Returns the levels, highest priority first.
    #[must_use]
    pub const fn levels(&self) -> &[S; N] {
        &self.0
    }
}

impl<S: Energy, const N: usize> Lexicographic<S, N> {
    /// Returns the index of the first level that is not zero, the one that decides a move.
    ///
    /// `None` if every level is zero, or if there are no levels.
    #[must_use]
    pub fn deciding_level(&self) -> Option<usize> {
        self.0.iter().position(|&level| level != S::ZERO)
    }

    /// Returns the energy change and the temperature of the level that decides `self`.
    ///
    /// A change of all zeros is decided at the last level. `None` only if `N` is zero.
    fn deciding(&self, temperature: [S::Temperature; N]) -> Option<(S, S::Temperature)> {
        let level = self.deciding_level().or(N.checked_sub(1))?;

        Some((*self.0.get(level)?, *temperature.get(level)?))
    }
}

impl<S, const N: usize> From<[S; N]> for Lexicographic<S, N> {
    fn from(levels: [S; N]) -> Self {
        Self(levels)
    }
}

impl<S: Energy, const N: usize> Default for Lexicographic<S, N> {
    /// Returns the energy with every level at zero.
    fn default() -> Self {
        Self::ZERO
    }
}

impl<S: Energy, const N: usize> Sub for Lexicographic<S, N> {
    type Output = Self;

    /// Subtracts level by level.
    fn sub(self, other: Self) -> Self {
        let mut levels = self.0;

        for (level, subtrahend) in levels.iter_mut().zip(other.0) {
            *level = *level - subtrahend;
        }

        Self(levels)
    }
}

impl<S: Energy, const N: usize> Energy for Lexicographic<S, N> {
    type Temperature = [S::Temperature; N];
    type LogProbability = S::LogProbability;

    const ZERO: Self = Self([S::ZERO; N]);
    const FROZEN: Self::Temperature = [S::FROZEN; N];

    fn is_nan(self) -> bool {
        self.0.iter().any(|level| level.is_nan())
    }

    fn add_delta(self, delta: Self) -> Self {
        let mut levels = self.0;

        for (level, change) in levels.iter_mut().zip(delta.0) {
            *level = level.add_delta(change);
        }

        Self(levels)
    }

    fn check_temperature(temperature: Self::Temperature) -> Result<(), Error> {
        temperature.into_iter().try_for_each(S::check_temperature)
    }

    fn within_threshold(self, threshold: Self::Temperature) -> bool {
        self.deciding(threshold)
            .is_none_or(|(delta, level_threshold)| delta.within_threshold(level_threshold))
    }

    fn accept_swap<R: Rng + ?Sized>(
        difference: Self,
        temperature_a: Self::Temperature,
        temperature_b: Self::Temperature,
        rng: &mut R,
    ) -> Result<bool, Error> {
        if difference.is_nan() {
            return Err(Error::NonFiniteEnergy);
        }

        let Some(level) = difference.deciding_level() else {
            return Ok(true);
        };

        match (
            difference.0.get(level),
            temperature_a.get(level),
            temperature_b.get(level),
        ) {
            (Some(&level_difference), Some(&level_a), Some(&level_b)) => {
                S::accept_swap(level_difference, level_a, level_b, rng)
            }
            _ => Ok(true),
        }
    }

    fn accept<R: Rng + ?Sized>(
        delta: Self,
        temperature: Self::Temperature,
        log_q_forward: Self::LogProbability,
        log_q_reverse: Self::LogProbability,
        rng: &mut R,
    ) -> Result<bool, Error> {
        if delta.is_nan() {
            return Err(Error::NonFiniteEnergy);
        }

        match delta.deciding(temperature) {
            Some((level_delta, level_temperature)) => S::accept(
                level_delta,
                level_temperature,
                log_q_forward,
                log_q_reverse,
                rng,
            ),
            None => Ok(true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Lexicographic;
    use crate::integer::tests::Fixed;
    use crate::{Energy, Error, FixedLogProbability, FixedTemperature};

    /// Decides an integer move of three levels with a symmetric kernel.
    fn decide(delta: [i32; 3], temperature: [u32; 3], word: u32) -> (bool, u32) {
        let zero = FixedLogProbability::ZERO;
        let mut rng = Fixed::new(word);
        let accepted = Lexicographic::accept(
            Lexicographic(delta),
            temperature.map(FixedTemperature::from_integer),
            zero,
            zero,
            &mut rng,
        )
        .unwrap();

        (accepted, rng.draws)
    }

    /// Comparison, subtraction and accumulation work level by level, in priority order.
    #[test]
    fn arithmetic_is_levelwise_and_order_is_lexicographic() {
        let low = Lexicographic([1, 50, -3]);
        let high = Lexicographic([1, 51, -900]);

        assert!(low < high);
        assert_eq!((high - low).0, [0, 1, -897]);
        assert_eq!(low.add_delta(high - low), high);
        assert_eq!(Lexicographic::<i64, 2>::ZERO.0, [0, 0]);
        assert_eq!(Lexicographic([0.0, 2.5]).deciding_level(), Some(1));
        assert_eq!(Lexicographic([0, 0]).deciding_level(), None);
    }

    /// An improvement in the first changed level is accepted whatever follows it.
    #[test]
    fn first_changed_level_decides() {
        assert_eq!(decide([0, -1, 1_000_000], [0, 0, 0], 0), (true, 0));
        assert_eq!(decide([0, 1, -1_000_000], [0, 0, 5], 0), (false, 0));
        assert_eq!(decide([-1, 9, 9], [0, 0, 0], u32::MAX), (true, 0));
    }

    /// A worsening first changed level is decided at its own temperature.
    #[test]
    fn deciding_level_uses_its_own_temperature() {
        // Level one worsens by 2 at temperature 10: a lucky sample accepts, an unlucky one
        // rejects. The hot last level does not matter.
        assert_eq!(decide([0, 2, -5], [0, 10, 1_000], 0), (true, 1));
        assert_eq!(decide([0, 2, -5], [0, 10, 1_000], u32::MAX), (false, 1));
    }

    /// A move that changes nothing is accepted without a draw.
    #[test]
    fn unchanged_energy_is_accepted() {
        assert_eq!(decide([0, 0, 0], [0, 0, 0], u32::MAX), (true, 0));
    }

    /// The threshold of the deciding level applies.
    #[test]
    fn threshold_of_the_deciding_level_applies() {
        let thresholds = [0.0, 2.0];

        assert!(Lexicographic([0.0, 2.0]).within_threshold(thresholds));
        assert!(!Lexicographic([0.0, 2.5]).within_threshold(thresholds));
        assert!(!Lexicographic([1.0e-9, -50.0]).within_threshold(thresholds));
        assert!(Lexicographic([-1.0, 50.0]).within_threshold(thresholds));
    }

    /// NaN in any level and an invalid temperature in any level are reported.
    #[test]
    fn invalid_levels_are_reported() {
        let mut rng = Fixed::new(0);
        let nan = Lexicographic([0.0, f64::NAN]);

        assert!(nan.is_nan());
        assert_eq!(
            Lexicographic::accept(nan, [1.0, 1.0], 0.0, 0.0, &mut rng),
            Err(Error::NonFiniteEnergy)
        );
        assert_eq!(
            Lexicographic::<f64, 2>::check_temperature([1.0, -1.0]),
            Err(Error::InvalidTemperature)
        );
        assert_eq!(
            Lexicographic::<f64, 2>::check_temperature([0.0, 3.0]),
            Ok(())
        );
    }

    /// Replicas exchange by the first level in which they differ.
    #[test]
    fn exchange_is_decided_by_the_first_differing_level() {
        let mut rng = Fixed::new(u32::MAX);
        let cold = [1_u32, 1].map(FixedTemperature::from_integer);
        let hot = [4_u32, 4].map(FixedTemperature::from_integer);

        // The cold replica has more violations: it takes the other state, whatever the cost.
        assert_eq!(
            Lexicographic::accept_swap(Lexicographic([1, -500]), cold, hot, &mut rng),
            Ok(true)
        );
        // Equal violations, cold replica cheaper: the unlucky sample keeps it.
        assert_eq!(
            Lexicographic::accept_swap(Lexicographic([0, -500]), cold, hot, &mut rng),
            Ok(false)
        );
        assert_eq!(
            Lexicographic::accept_swap(Lexicographic([0, 0]), cold, hot, &mut rng),
            Ok(true)
        );
        assert_eq!(rng.draws, 1);
    }

    /// With no levels there is nothing to decide.
    #[test]
    fn zero_levels_accept_everything() {
        let mut rng = Fixed::new(0);
        let empty = Lexicographic::<f32, 0>([]);

        assert_eq!(
            Lexicographic::accept(empty, [], 0.0, 0.0, &mut rng),
            Ok(true)
        );
        assert!(empty.within_threshold([]));
    }
}
