//! The move generators stay within their radius and are symmetric.

use nalgebra::SVector;
use temper_san::nalgebra::{AxisStep, BoxStep, Continuous};
use temper_san::rng::Xoshiro256PlusPlus;
use temper_san::{Error, Proposal};

/// A problem in five dimensions whose objective does not matter.
fn problem() -> Continuous<fn(&SVector<f32, 5>) -> f32, f32, 5> {
    Continuous::new(SVector::sum, SVector::zeros())
}

/// Sample count of the statistical checks.
const DRAWS: u16 = 20_000;

/// Box steps fill the box, never touch its faces and average to zero on every axis.
#[test]
fn box_steps_are_bounded_and_centered() {
    let problem = problem();
    let mut step = BoxStep::new(0.5_f32).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    let mut sum = SVector::<f32, 5>::zeros();
    let mut reach = 0.0_f32;

    for _ in 0..DRAWS {
        let displacement = step.propose(&problem, &mut rng);

        assert!(displacement.amax() < 0.5);
        assert!(displacement.iter().all(|&offset| offset != 0.0));
        reach = reach.max(displacement.amax());
        sum += displacement;
    }

    assert!(reach > 0.49);
    assert!((sum / f32::from(DRAWS)).amax() < 0.01);
}

/// Axis steps move exactly one coordinate and visit every coordinate about equally often.
#[test]
fn axis_steps_move_one_coordinate() {
    let problem = problem();
    let mut step = AxisStep::new(2.0_f32).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let mut visits = [0_u16; 5];

    for _ in 0..DRAWS {
        let displacement = step.propose(&problem, &mut rng);
        let moved: Vec<usize> = (0..5).filter(|&row| displacement[row] != 0.0).collect();

        assert_eq!(moved.len(), 1);
        assert!(displacement.amax() < 2.0);
        visits[moved[0]] += 1;
    }

    for count in visits {
        assert!(count.abs_diff(DRAWS / 5) < DRAWS / 50, "{visits:?}");
    }
}

/// The same seed yields the same displacements, and the negative of a displacement is on
/// the same grid: the proposal is reproducible and exactly symmetric.
#[test]
fn steps_are_reproducible_and_symmetric() {
    let problem = Continuous::new(|p: &SVector<f64, 3>| p.sum(), SVector::zeros());
    let mut step = BoxStep::new(1.0_f64).unwrap();
    let mut first = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut second = Xoshiro256PlusPlus::seed_from_u64(11);

    for _ in 0..100 {
        let displacement = step.propose(&problem, &mut first);

        assert_eq!(displacement, step.propose(&problem, &mut second));

        for offset in displacement.iter() {
            let scaled = (offset * 8_388_608.0).abs();

            assert_eq!(scaled.fract(), 0.0);
            assert_eq!(scaled % 2.0, 1.0);
        }
    }
}

/// Radii that are zero, negative or not finite are refused.
#[test]
fn invalid_radii_are_refused() {
    for radius in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(BoxStep::new(radius), Err(Error::InvalidParameter));
        assert_eq!(AxisStep::new(radius), Err(Error::InvalidParameter));
    }

    assert_eq!(
        AxisStep::new(0.5_f32).unwrap().radius().to_bits(),
        0.5_f32.to_bits()
    );
    assert_eq!(
        BoxStep::new(0.5_f64).unwrap().radius().to_bits(),
        0.5_f64.to_bits()
    );
}
