//! Estimating material parameters of a finite element model with a Kalman filter.
//!
//! A cantilever has two regions whose Young's moduli are unknown, and the tip region slowly
//! loses stiffness. Two deflection sensors are read once per load cycle. An unscented
//! Kalman filter from [`minikalman`] tracks both moduli; its measurement model is a
//! [`femto::solve`] plane-stress solve per sigma point ([`Cantilever::deflections`]).
//!
//! The example ties the two crates together at application level, as ADR 0001 asks: neither
//! `femto` nor `minikalman` knows the other. Run it with `cargo run -p kalman-stiffness`.

#![forbid(unsafe_code)]

pub mod model;
pub mod tracking;

pub use model::Cantilever;
pub use tracking::{Experiment, Sample, run};
