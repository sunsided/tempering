//! Prints the bounds on the relative tip deflection from interval arithmetic, from the
//! polynomial zonotope and from sampled full solves.

#![forbid(unsafe_code)]

use uncertain_loads::enclosure::{
    bound_linear, bound_linear_from_box, bound_linear_split, interval_box, sparse_polynomial,
};
use uncertain_loads::{Cantilever, Case, Uncertainty};

/// Number of sampled factors per quantity, so `SAMPLES^3` full solves.
const SAMPLES: u32 = 5;

/// The weights of `w_tip - w_mid`, the deflection of the tip relative to mid-span.
const RELATIVE: [f64; 2] = [-1.0, 1.0];

fn main() -> Result<(), femto::Error> {
    let model = Cantilever::new()?;
    let uncertainty = Uncertainty::NOMINAL;
    let set = sparse_polynomial(&model, &uncertainty);
    let naive = interval_box(&model, &uncertainty);

    println!(
        "readings (interval arithmetic): w_mid in [{:.4}, {:.4}], w_tip in [{:.4}, {:.4}]",
        naive.0[0].lo, naive.0[0].hi, naive.0[1].lo, naive.0[1].hi
    );

    let from_box = bound_linear_from_box(&naive, RELATIVE);
    let from_set = bound_linear(&set, RELATIVE);
    let refined = bound_linear_split(&set, RELATIVE, 2);
    let sampled = sampled_range(&model, &uncertainty)?;

    println!("w_tip - w_mid:");
    println!(
        "  interval arithmetic  [{:.4}, {:.4}]",
        from_box.lo, from_box.hi
    );
    println!(
        "  polynomial zonotope  [{:.4}, {:.4}]",
        from_set.lo, from_set.hi
    );
    println!(
        "  ... split 2 rounds   [{:.4}, {:.4}]",
        refined.lo, refined.hi
    );
    println!(
        "  {} full solves       [{:.4}, {:.4}]",
        SAMPLES.pow(3),
        sampled[0],
        sampled[1]
    );

    Ok(())
}

/// Returns the smallest and largest `w_tip - w_mid` over a grid of full solves.
fn sampled_range(model: &Cantilever, uncertainty: &Uncertainty) -> Result<[f64; 2], femto::Error> {
    let mut range = [f64::INFINITY, f64::NEG_INFINITY];

    for case in grid(uncertainty) {
        let [mid, tip] = model.solve(&case)?;
        range = [range[0].min(tip - mid), range[1].max(tip - mid)];
    }

    Ok(range)
}

/// Returns the sampled cases: [`SAMPLES`] evenly spaced factors per quantity.
fn grid(uncertainty: &Uncertainty) -> Vec<Case> {
    let factor = |index: u32| 2.0 * f64::from(index) / f64::from(SAMPLES - 1) - 1.0;
    let mut cases = Vec::new();

    for alpha in 0..SAMPLES {
        for beta in 0..SAMPLES {
            for gamma in 0..SAMPLES {
                cases.push(uncertainty.case(factor(alpha), factor(beta), factor(gamma)));
            }
        }
    }

    cases
}
