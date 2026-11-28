//! The set of sensor readings over all uncertain cases, and bounds derived from it.
//!
//! The uncertainty is a box of cases: the compliance `1 / E`, the end shear `P` and the
//! mid-span load `Q` each lie in an interval and are written as `center + radius · factor`
//! with a factor in `[-1, 1]`: `alpha` for the compliance, `beta` for `P`, `gamma` for `Q`.
//! Multiplying out the response gives a polynomial in the factors:
//!
//! ```text
//! w = c (P g_end + Q g_mid)                              center
//!   + c dP g_end · beta + c dQ g_mid · gamma            the loads alone
//!   + dc (P g_end + Q g_mid) · alpha                    the stiffness alone
//!   + dc dP g_end · alpha beta + dc dQ g_mid · alpha gamma   both together
//! ```
//!
//! - [`sparse_polynomial`] keeps that polynomial: the set is represented exactly, and any
//!   linear function of the readings is bounded through it ([`bound_linear`]).
//! - [`interval_box`] is plain interval arithmetic on each reading. Each interval is exact
//!   here, because the response grows monotonically in every factor, but the box forgets
//!   that the two readings move together.
//!
//! The difference shows in the deflection of the tip relative to mid-span, `w_tip - w_mid`:
//! the box can only subtract the extremes of independent intervals.

use nalgebra::{DMatrix, DVector};
use polyzonotope::{FactorId, Interval, IntervalBox, SparsePolyZonotope};

use crate::{Cantilever, Case};

/// The uncertain cases: an interval per quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uncertainty {
    /// Young's modulus, `[lowest, highest]`.
    pub modulus: [f64; 2],
    /// Downward end shear, `[lowest, highest]`.
    pub end: [f64; 2],
    /// Downward mid-span load, `[lowest, highest]`.
    pub mid: [f64; 2],
}

impl Uncertainty {
    /// A modulus within 10 % of 1000, an end shear within 20 % of one, and a mid-span load
    /// of up to two.
    pub const NOMINAL: Self = Self {
        modulus: [900.0, 1100.0],
        end: [0.8, 1.2],
        mid: [0.0, 2.0],
    };

    /// Returns the case at the factors `alpha` (compliance), `beta` (end shear) and `gamma`
    /// (mid-span load), each in `[-1, 1]`.
    #[must_use]
    pub fn case(&self, alpha: f64, beta: f64, gamma: f64) -> Case {
        let (compliance, compliance_radius) = self.compliance();

        Case {
            modulus: 1.0 / (compliance + compliance_radius * alpha),
            end: center(self.end) + radius(self.end) * beta,
            mid: center(self.mid) + radius(self.mid) * gamma,
        }
    }

    /// Returns the center and the radius of the compliance interval `[1 / E_max, 1 / E_min]`.
    fn compliance(&self) -> (f64, f64) {
        let bounds = [1.0 / self.modulus[1], 1.0 / self.modulus[0]];

        (center(bounds), radius(bounds))
    }
}

/// Returns the midpoint of an interval.
fn center(bounds: [f64; 2]) -> f64 {
    f64::midpoint(bounds[0], bounds[1])
}

/// Returns the half width of an interval.
fn radius(bounds: [f64; 2]) -> f64 {
    0.5 * (bounds[1] - bounds[0])
}

/// The exact set of readings `[w_mid, w_tip]` as a sparse polynomial zonotope.
///
/// Its factors are, in this order, the compliance, the end shear and the mid-span load,
/// so [`SparsePolyZonotope::evaluate`] with `[alpha, beta, gamma]` gives the readings of
/// [`Uncertainty::case`] at the same factors.
///
/// # Panics
///
/// Never: the shapes built here always fit.
#[must_use]
pub fn sparse_polynomial(model: &Cantilever, uncertainty: &Uncertainty) -> SparsePolyZonotope {
    let (c, dc) = uncertainty.compliance();
    let (p, dp) = (center(uncertainty.end), radius(uncertainty.end));
    let (q, dq) = (center(uncertainty.mid), radius(uncertainty.mid));
    let response = |end: f64, mid: f64| {
        [0, 1].map(|sensor| end * model.unit_end[sensor] + mid * model.unit_mid[sensor])
    };

    let middle = response(c * p, c * q);
    let columns = [
        response(c * dp, 0.0),
        response(0.0, c * dq),
        response(dc * p, dc * q),
        response(dc * dp, 0.0),
        response(0.0, dc * dq),
    ];
    let exponents: [[u32; 5]; 3] = [
        [0, 0, 1, 1, 1], // alpha: compliance
        [1, 0, 0, 1, 0], // beta: end shear
        [0, 1, 0, 0, 1], // gamma: mid-span load
    ];

    SparsePolyZonotope::new(
        DVector::from_column_slice(&middle),
        DMatrix::from_fn(2, columns.len(), |row, column| columns[column][row]),
        DMatrix::zeros(2, 0),
        DMatrix::from_fn(3, columns.len(), |row, column| exponents[row][column]),
        FactorId::fresh_n(3),
    )
    .expect("two rows, five generators and three distinct factors fit together")
}

/// Bounds `weights · w` over the set, through the polynomial zonotope.
///
/// The map keeps the dependence on the factors, so the bound is the interval hull of an
/// exact one-dimensional set: tight up to the hull's treatment of the product terms.
#[must_use]
pub fn bound_linear(set: &SparsePolyZonotope, weights: [f64; 2]) -> Interval {
    let map = DMatrix::from_row_slice(1, 2, &weights);

    set.linear_map(&map).interval_hull().0[0]
}

/// Like [`bound_linear`], after splitting the set `rounds` times along each factor.
///
/// Each split halves the range of one factor, which shrinks the overestimate of the product
/// terms; `rounds` rounds over three factors give `8^rounds` pieces, whose hulls are joined.
///
/// # Panics
///
/// Never: splitting starts from one piece and never removes one.
#[must_use]
pub fn bound_linear_split(set: &SparsePolyZonotope, weights: [f64; 2], rounds: u32) -> Interval {
    let map = DMatrix::from_row_slice(1, 2, &weights);
    let mut pieces = vec![set.linear_map(&map)];

    for _ in 0..rounds {
        for factor in 0..set.ids().len() {
            pieces = pieces
                .iter()
                .flat_map(|piece| halves(piece, factor))
                .collect();
        }
    }

    pieces
        .iter()
        .map(|piece| piece.interval_hull().0[0])
        .reduce(|a, b| Interval::new(a.lo.min(b.lo), a.hi.max(b.hi)))
        .expect("there is at least one piece")
}

/// Splits `piece` along its factor in row `factor`; a split gives the halves fresh ids in the
/// same rows. A piece whose factor has dropped out is kept whole.
fn halves(piece: &SparsePolyZonotope, factor: usize) -> Vec<SparsePolyZonotope> {
    match piece.ids().get(factor) {
        Some(&id) if piece.can_split(id) => {
            let (lower, upper) = piece.split(id);
            vec![lower, upper]
        }
        _ => vec![piece.clone()],
    }
}

/// Bounds `weights · w` from the box of interval arithmetic.
#[must_use]
pub fn bound_linear_from_box(bounds: &IntervalBox, weights: [f64; 2]) -> Interval {
    let terms = [0, 1].map(|sensor| scale(bounds.0[sensor], weights[sensor]));

    Interval::new(terms[0].lo + terms[1].lo, terms[0].hi + terms[1].hi)
}

/// Interval arithmetic: `[c] · ([P] · g_end + [Q] · g_mid)`, one reading at a time.
#[must_use]
pub fn interval_box(model: &Cantilever, uncertainty: &Uncertainty) -> IntervalBox {
    let compliance = Interval::new(1.0 / uncertainty.modulus[1], 1.0 / uncertainty.modulus[0]);
    let end = Interval::new(uncertainty.end[0], uncertainty.end[1]);
    let mid = Interval::new(uncertainty.mid[0], uncertainty.mid[1]);
    let reading = |sensor: usize| {
        let load = add(
            scale(end, model.unit_end[sensor]),
            scale(mid, model.unit_mid[sensor]),
        );

        multiply(compliance, load)
    };

    IntervalBox(vec![reading(0), reading(1)])
}

/// Returns `[a] · s`.
fn scale(a: Interval, s: f64) -> Interval {
    let ends = [a.lo * s, a.hi * s];

    Interval::new(ends[0].min(ends[1]), ends[0].max(ends[1]))
}

/// Returns `[a] + [b]`.
fn add(a: Interval, b: Interval) -> Interval {
    Interval::new(a.lo + b.lo, a.hi + b.hi)
}

/// Returns `[a] · [b]`.
fn multiply(a: Interval, b: Interval) -> Interval {
    let products = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
    let lo = products.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = products.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    Interval::new(lo, hi)
}
