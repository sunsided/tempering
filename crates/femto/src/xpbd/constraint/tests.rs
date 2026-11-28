//! Tests of the built-in constraints: gradients against finite differences, and the
//! projection against hand-computed results.

extern crate std;

use std::vec::Vec;

use tempering_core::gradient::{Differentiable, check};

use super::{Attachment, Constraint, ConstraintSet, Distance, Group, Volume};
use crate::xpbd::Vec3;

/// A constraint seen as a function of the flattened positions of its particles.
struct Flattened<C, const N: usize>(C);

impl<C: Constraint<f64, N>, const N: usize> Flattened<C, N> {
    /// Unflattens `x` into `N` positions.
    fn positions(x: &[f64]) -> [Vec3<f64>; N] {
        core::array::from_fn(|i| [x[3 * i], x[3 * i + 1], x[3 * i + 2]])
    }
}

impl<C: Constraint<f64, N>, const N: usize> Differentiable<f64> for Flattened<C, N> {
    fn dim(&self) -> usize {
        3 * N
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        self.0
            .evaluate(&Self::positions(x))
            .map_or(f64::NAN, |(c, _)| c)
    }

    fn gradient(&self, x: &[f64], gradient: &mut [f64], _scratch: &mut [f64]) -> f64 {
        let Some((value, gradients)) = self.0.evaluate(&Self::positions(x)) else {
            gradient.fill(f64::NAN);
            return f64::NAN;
        };

        for (chunk, g) in gradient.chunks_exact_mut(3).zip(&gradients) {
            chunk.copy_from_slice(g);
        }

        value
    }
}

/// Asserts that the gradient of `constraint` matches central differences at `x`.
fn assert_gradient<C: Constraint<f64, N>, const N: usize>(constraint: C, x: &[f64]) {
    let function = Flattened(constraint);
    let mut workspace = [0.0; 24];
    let report = check::gradient(&function, x, check::default_step(), &mut workspace).unwrap();

    assert!(report.is_within(1e-8), "{report:?}");
}

/// The distance gradient, two-sided and as a tether, is exact.
#[test]
fn distance_gradient() {
    let x = [0.1, 0.2, -0.3, 1.0, 0.7, 0.4];

    assert_gradient(Distance::new(0, 1, 0.5, 0.0), &x);
    assert_gradient(Distance::tether(0, 1, 0.5, 0.0), &x);
}

/// The volume gradient is exact on a skewed tetrahedron.
#[test]
fn volume_gradient() {
    let x = [0.0, 0.1, 0.0, 1.2, 0.0, 0.3, 0.1, 0.9, -0.2, 0.2, 0.3, 1.1];

    assert_gradient(
        Volume {
            particles: [0, 1, 2, 3],
            rest: 0.5,
            compliance: 0.0,
        },
        &x,
    );
}

/// The attachment gradient is exact.
#[test]
fn attachment_gradient() {
    assert_gradient(
        Attachment {
            particle: 0,
            target: [1.0, -2.0, 0.5],
            compliance: 0.0,
        },
        &[0.3, 0.4, -0.1],
    );
}

/// One rigid projection of a stretched link between equal masses meets in the middle.
#[test]
fn rigid_distance_projection_is_exact() {
    let mut positions = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let links = [Distance::new(0, 1, 1.0, 0.0)];
    let mut lambdas = [0.0];
    let mut group = Group::new(&links, &mut lambdas).unwrap();

    group.project(&mut positions, &[1.0, 1.0], 0.01);

    assert_eq!(positions, [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
    assert!(group.lambdas()[0] < 0.0);
}

/// A compliant projection moves only part of the way, by `w / (w + alpha / h^2)`.
#[test]
fn compliant_projection_is_partial() {
    let mut positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let links = [Distance::new(0, 1, 1.0, 0.01)];
    let mut lambdas = [0.0];
    let mut group = Group::new(&links, &mut lambdas).unwrap();

    // alpha / h^2 = 1, inverse masses 0 and 1: the free end moves half the error.
    group.project(&mut positions, &[0.0, 1.0], 0.01);

    assert_eq!(positions[1], [1.5, 0.0, 0.0]);
}

/// A slack tether does nothing, a stretched one pulls back to its rest length.
#[test]
fn tether_is_one_sided() {
    let links = [Distance::tether(0, 1, 1.0, 0.0)];
    let mut lambdas = [0.0];
    let mut group = Group::new(&links, &mut lambdas).unwrap();
    let mut slack = [[0.0; 3], [0.5, 0.0, 0.0]];
    let mut taut = [[0.0; 3], [2.0, 0.0, 0.0]];

    group.project(&mut slack, &[0.0, 1.0], 1.0);
    group.project(&mut taut, &[0.0, 1.0], 1.0);

    assert_eq!(slack[1], [0.5, 0.0, 0.0]);
    assert_eq!(taut[1], [1.0, 0.0, 0.0]);
}

/// Validation catches indices out of range and negative compliance, also inside tuples.
#[test]
fn validation() {
    let bad_index = [Distance::new(0, 5, 1.0, 0.0)];
    let bad_compliance = [Distance::new(0, 1, 1.0, -1.0)];
    let fine = [Distance::new(0, 1, 1.0, 0.0)];
    let mut l1 = [0.0];
    let mut l2 = [0.0];
    let mut l3 = [0.0];

    let index = Group::new(&bad_index, &mut l1).unwrap();
    let compliance = Group::new(&bad_compliance, &mut l2).unwrap();
    let good = Group::new(&fine, &mut l3).unwrap();

    assert_eq!(index.validate(2), Err(crate::Error::InvalidStructure));
    assert!(compliance.validate(2).is_err());
    assert!((good, compliance).validate(2).is_err());
    assert!(Group::new(&fine, &mut [0.0_f64; 0]).is_err());
}

/// The stored energy is `C^2 / (2 alpha)` summed over a tuple of groups.
#[test]
fn potential_sums_over_groups() {
    let positions: Vec<Vec3<f64>> = std::vec![[0.0; 3], [2.0, 0.0, 0.0]];
    let springs = [Distance::new(0, 1, 1.0, 0.5)];
    let rigid = [Distance::new(0, 1, 1.0, 0.0)];
    let mut l1 = [0.0];
    let mut l2 = [0.0];
    let set = (
        Group::new(&springs, &mut l1).unwrap(),
        Group::new(&rigid, &mut l2).unwrap(),
    );

    assert_eq!(set.potential(&positions), 1.0);
    assert_eq!(set.len(), 2);
}
