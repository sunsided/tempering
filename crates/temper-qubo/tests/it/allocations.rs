//! Warm sampler calls allocate nothing.
//!
//! `allocation_counter` counts the allocations of the current thread only, so tests that
//! run in parallel do not disturb the count.

use planning_qubo::{Sampler, Unlimited};
use temper_san::Budget;

use crate::support::{annealer, chain_model, temperer};

/// Warm annealing calls, on the same model and on a model of the same shape, allocate
/// nothing.
#[test]
fn warm_annealing_calls_do_not_allocate() {
    let (first, second) = (chain_model(0), chain_model(1));
    let mut sampler = annealer(1);

    let cold = allocation_counter::measure(|| {
        let _ = sampler.sample(&first, Unlimited).expect("valid model");
    });
    assert!(cold.count_total > 0, "the counter must see the cold call");

    let info = allocation_counter::measure(|| {
        let _ = sampler.sample(&first, Unlimited).expect("valid model");
        let _ = sampler
            .sample(&second, Budget::Steps(37))
            .expect("valid model");
        let _ = sampler.resume(Unlimited).expect("a run exists");
    });
    assert_eq!(info.count_total, 0);
}

/// Warm tempering calls, on the same model and on a model of the same shape, allocate
/// nothing: the replicas share one model, and the previous model's buffers are reused.
#[test]
fn warm_tempering_calls_do_not_allocate() {
    let (first, second) = (chain_model(0), chain_model(1));
    let mut sampler = temperer(1);

    let cold = allocation_counter::measure(|| {
        let _ = sampler.sample(&first, Unlimited).expect("valid model");
        let _ = sampler.sample(&second, Unlimited).expect("valid model");
    });
    assert!(cold.count_total > 0, "the counter must see the cold calls");

    let info = allocation_counter::measure(|| {
        let _ = sampler.sample(&first, Unlimited).expect("valid model");
        let _ = sampler
            .sample(&second, Budget::Steps(37))
            .expect("valid model");
        let _ = sampler.resume(Unlimited).expect("a run exists");
    });
    assert_eq!(info.count_total, 0);
}
