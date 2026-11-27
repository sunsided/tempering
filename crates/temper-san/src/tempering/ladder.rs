//! Temperature ladders for parallel tempering.

use crate::{Error, FixedGeometric, FixedTemperature, Real};

/// Returns `N` temperatures in geometric progression from `coldest` to `hottest`.
///
/// Rung zero is `coldest`, the last rung is `hottest`, and neighboring rungs have a
/// constant ratio. Constant ratios give roughly constant exchange rates between neighbors
/// when the heat capacity of the problem does not change much over the range, which makes
/// this the standard first choice for a ladder.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] unless `coldest` is finite and positive and
/// `hottest` is finite and at least `coldest`. An empty ladder (`N == 0`) is refused too.
///
/// # Examples
///
/// ```
/// use temper_san::geometric_ladder;
///
/// let ladder: [f64; 4] = geometric_ladder(1.0, 8.0)?;
///
/// assert_eq!(ladder[0], 1.0);
/// assert!((ladder[1] - 2.0).abs() < 1.0e-12);
/// assert_eq!(ladder[3], 8.0);
/// # Ok::<(), temper_san::Error>(())
/// ```
pub fn geometric_ladder<S: Real, const N: usize>(coldest: S, hottest: S) -> Result<[S; N], Error> {
    let range_ok = coldest.is_finite() && coldest > S::ZERO && hottest.is_finite();

    if !range_ok || hottest < coldest || N == 0 {
        return Err(Error::InvalidParameter);
    }

    let log_range = (hottest / coldest).ln();
    let last = N - 1;

    Ok(core::array::from_fn(|rung| {
        if rung == 0 {
            coldest
        } else if rung == last {
            hottest
        } else {
            coldest * (log_range * fraction(rung, last)).exp()
        }
    }))
}

/// Returns `numerator / denominator` as a real number, for small ladder indices.
fn fraction<S: Real>(numerator: usize, denominator: usize) -> S {
    S::from_count(numerator as u64) / S::from_count(denominator as u64)
}

/// Returns `N` fixed-point temperatures in geometric progression from `coldest` to
/// `hottest`, computed with integer operations only.
///
/// The integer counterpart of [`geometric_ladder`], for integer energies. The ratio comes
/// from [`FixedGeometric::between`], so this is a `const fn`: a firmware can keep its
/// ladder in a `const` item.
///
/// # Errors
///
/// Returns [`Error::InvalidParameter`] if `coldest` is zero, if `hottest` is below
/// `coldest`, or if `N` is zero.
///
/// # Examples
///
/// ```
/// use temper_san::{FixedTemperature, fixed_geometric_ladder};
///
/// const LADDER: [FixedTemperature; 4] = match fixed_geometric_ladder(
///     FixedTemperature::from_integer(1),
///     FixedTemperature::from_integer(8),
/// ) {
///     Ok(ladder) => ladder,
///     Err(_) => panic!("valid ladder parameters"),
/// };
///
/// assert_eq!(LADDER[0], FixedTemperature::from_integer(1));
/// assert_eq!(LADDER[1], FixedTemperature::from_integer(2));
/// assert_eq!(LADDER[3], FixedTemperature::from_integer(8));
/// ```
pub const fn fixed_geometric_ladder<const N: usize>(
    coldest: FixedTemperature,
    hottest: FixedTemperature,
) -> Result<[FixedTemperature; N], Error> {
    if N == 0 {
        return Err(Error::InvalidParameter);
    }

    let mut ladder = [coldest; N];

    if N == 1 {
        return if coldest.is_zero() || hottest.to_bits() < coldest.to_bits() {
            Err(Error::InvalidParameter)
        } else {
            Ok(ladder)
        };
    }

    let last = N - 1;
    let cooling = match FixedGeometric::between(hottest, coldest, last as u64) {
        Ok(cooling) => cooling,
        Err(error) => return Err(error),
    };

    // Rung zero stays exactly `coldest`; the others are read off the cooling curve, which
    // starts at `hottest`.
    let mut rung = 1;

    while rung < N {
        ladder[rung] = cooling.at((last - rung) as u64);
        rung += 1;
    }

    Ok(ladder)
}

#[cfg(test)]
mod tests {
    use super::{fixed_geometric_ladder, geometric_ladder};
    use crate::{Error, FixedTemperature};

    /// Neighboring rungs have a constant ratio and the ends are exact.
    #[test]
    fn ladder_is_geometric() {
        let ladder: [f64; 6] = geometric_ladder(0.5, 16.0).unwrap();

        assert_eq!(ladder[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(ladder[5].to_bits(), 16.0_f64.to_bits());

        for pair in ladder.windows(2) {
            assert!((pair[1] / pair[0] - 2.0).abs() < 1.0e-12);
        }

        let single: [f32; 1] = geometric_ladder(3.0, 3.0).unwrap();
        assert_eq!(single[0].to_bits(), 3.0_f32.to_bits());
    }

    /// Ranges without a meaning are refused.
    #[test]
    fn ladder_validates_its_range() {
        assert_eq!(
            geometric_ladder::<f64, 3>(0.0, 1.0),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            geometric_ladder::<f64, 3>(2.0, 1.0),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            geometric_ladder::<f64, 3>(1.0, f64::INFINITY),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            geometric_ladder::<f64, 0>(1.0, 2.0),
            Err(Error::InvalidParameter)
        );
    }

    /// The fixed-point ladder is geometric up to rounding and ascends strictly.
    #[test]
    fn fixed_ladder_is_geometric() {
        let cold = FixedTemperature::from_f64(0.5).unwrap();
        let hot = FixedTemperature::from_integer(40);
        let ladder: [FixedTemperature; 5] = fixed_geometric_ladder(cold, hot).unwrap();
        let ratio = 80.0_f64.powf(0.25);

        assert_eq!(ladder[0], cold);
        assert_eq!(ladder[4], hot);

        for pair in ladder.windows(2) {
            #[expect(clippy::cast_precision_loss, reason = "small raw temperatures")]
            let measured = pair[1].to_bits() as f64 / pair[0].to_bits() as f64;

            assert!(pair[0] < pair[1]);
            assert!((measured - ratio).abs() < 1.0e-3, "{measured}");
        }
    }

    /// Ranges without a meaning are refused in fixed point too.
    #[test]
    fn fixed_ladder_validates_its_range() {
        let one = FixedTemperature::from_integer(1);
        let two = FixedTemperature::from_integer(2);

        assert_eq!(
            fixed_geometric_ladder::<3>(FixedTemperature::ZERO, two),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            fixed_geometric_ladder::<3>(two, one),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            fixed_geometric_ladder::<1>(two, one),
            Err(Error::InvalidParameter)
        );
        assert_eq!(
            fixed_geometric_ladder::<0>(one, two),
            Err(Error::InvalidParameter)
        );
        assert_eq!(fixed_geometric_ladder::<1>(one, two), Ok([one]));
    }
}
