//! The deterministic set of customers the example serves.

use temper_san::rng::SplitMix64;

use crate::{CUSTOMERS, MAP};

/// A customer: where it is and how much it orders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Customer {
    /// Position on the map, in kilometres.
    pub position: [f64; 2],
    /// Demand, in deliveries per week. Between one and five.
    pub demand: f64,
}

/// Returns a uniform number in `[0, 1)` from the upper 32 bits of the generator's output.
fn unit(rng: &mut SplitMix64) -> f64 {
    let bits = u32::try_from(rng.next() >> 32).expect("a 64-bit word shifted by 32 fits");

    f64::from(bits) / 4_294_967_296.0
}

/// Generates the customers of `seed`: four towns with a spread of customers each, so the
/// optimal depots are not simply the corners of the map.
#[must_use]
pub fn customers(seed: u64) -> [Customer; CUSTOMERS] {
    let mut rng = SplitMix64::new(seed);
    let towns: [[f64; 2]; 4] = core::array::from_fn(|_| {
        [
            MAP * (0.15 + 0.7 * unit(&mut rng)),
            MAP * (0.15 + 0.7 * unit(&mut rng)),
        ]
    });

    core::array::from_fn(|index| {
        let town = towns[index % towns.len()];
        let spread = 0.15 * MAP;

        Customer {
            position: [
                (town[0] + spread * (unit(&mut rng) - 0.5)).clamp(0.0, MAP),
                (town[1] + spread * (unit(&mut rng) - 0.5)).clamp(0.0, MAP),
            ],
            demand: 1.0 + 4.0 * unit(&mut rng),
        }
    })
}
