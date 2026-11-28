//! Further stochastic local-search methods, built on the annealing kernel of this module.
//!
//! `tempering` keeps one engine lean: one state, reversible moves, budgets, exact
//! replay. This module adds the methods around it that the research report lists for
//! later, each in its own module and each following the same rules: the problem stays with
//! the caller and is never cloned, nothing is allocated, every run is resumable under any
//! [`Budget`](tempering_core::Budget) and independent of how it is sliced.
//!
//! | Method | Module | Kind | Plugs into |
//! |---|---|---|---|
//! | Generalized simulated annealing (Tsallis) | [`tsallis`] | acceptance rule, schedule, visiting distribution | the `tempering` [`Annealer`](crate::Annealer) |
//! | Ingber's adaptive simulated annealing (ASA) | [`asa`] | proposal, schedule, re-annealing driver | the `tempering` [`Annealer`](crate::Annealer) |
//! | Basin hopping | [`basin`] | driver | any [`TransactionalProblem`](crate::TransactionalProblem) with [`Snapshot`](crate::Snapshot) |
//! | Tabu search | [`tabu`] | driver | any [`TransactionalProblem`](crate::TransactionalProblem) |
//! | Population annealing | [`population`] | driver over `N` replicas | any problem with [`Snapshot`](crate::Snapshot), float energies |
//! | Simulated quantum annealing | [`quantum`] | driver over Trotter slices | Ising and QUBO models |
//!
//! The drivers report a [`Progress`](tempering_core::Progress) like the annealer, accept
//! any [`BestTracker`](crate::BestTracker), and charge one step, one evaluation and
//! the reported work units per proposal.
//!
//! The module builds for `#![no_std]`, never allocates and contains no `unsafe` code.

pub mod asa;
pub mod basin;
mod meter;
pub mod population;
pub mod quantum;
pub mod tabu;
pub mod tsallis;

pub use asa::Asa;
pub use basin::BasinHopping;
pub use population::PopulationAnnealing;
pub use quantum::QuantumAnnealer;
pub use tabu::TabuSearch;
pub use tsallis::{Tsallis, TsallisSchedule, TsallisVisit};
