//! Integration tests of the truss bridge.

mod contract;
mod frames;
mod mechanisms;
mod outcome;
mod refine;

use temper_san::Proposal;
use temper_san::rng::Xoshiro256PlusPlus;
use truss_bridge::moves::Redesign;
use truss_bridge::{Bridge, Design, Weights};

/// Builds the bridge every run starts from, with the default weights.
fn ground() -> Bridge {
    Bridge::new(Design::ground_structure(), Weights::default()).unwrap()
}

/// Walks `bridge` through `moves` random proposals, each one committed, so that tests see
/// designs far from the ground structure.
fn scramble(bridge: &mut Bridge, moves: u32, seed: u64) {
    use temper_san::TransactionalProblem;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

    for _ in 0..moves {
        let mv = Redesign.propose(bridge, &mut rng);
        let (trial, evaluation) = bridge.begin(&mv);
        bridge.commit(&mv, trial, evaluation.delta);
    }
}
