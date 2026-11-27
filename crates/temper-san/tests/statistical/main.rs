//! Statistical tests: success rates over many seeds on a reference problem.
//!
//! A single seeded run says that nothing changed; it does not say that the method works. A
//! change to the acceptance rule that is subtly wrong can leave the code deterministic and
//! most runs plausible. These tests fix a problem with a known optimum, an evaluation
//! budget and a tolerance, run 100 seeds and require that at least 95 of them succeed.
//!
//! The tests are `#[ignore]`d so that the regular test run stays fast and so that a rare
//! statistical failure never blocks a pull request. The nightly workflow runs them with
//!
//! ```text
//! cargo test --release -p temper-san --test statistical -- --ignored
//! ```
//!
//! The bar separates working methods from broken ones on this instance: a descent that
//! refuses sideways moves reaches the target in about half of the runs, while every shipped
//! method reached it in all 100 when the tests were written.
//!
//! All runs are seeded, so a failure is reproducible: the message names the seeds that
//! missed the target.

mod success;
mod tour;
