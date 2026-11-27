//! Integration tests of the soft cantilever.

mod motion;
mod statics;

use soft_body_tet::{Cantilever, Model};

/// Builds the bar with the Stable Neo-Hookean model.
fn bar(refinement: usize) -> Cantilever {
    Cantilever::new(refinement, Model::stable_neo_hookean()).unwrap()
}
