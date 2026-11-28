//! Tells the tests, benchmarks and examples whether the ArrayFire library can be linked.
//!
//! The `arrayfire` crate links `libaf` from the directories its own build script searches,
//! and links nothing if the library is not there. The library code of this crate still
//! compiles then, but every binary that calls into ArrayFire fails to link. This script
//! searches the same directories, and sets `cfg(arrayfire_linked)` when the feature is on
//! and the library is there. Tests, benchmarks and examples check that cfg, so that
//! `--all-features` works on a machine without ArrayFire and the device runs are skipped.

use std::env;
use std::path::{Path, PathBuf};

/// The file names of the unified ArrayFire library on Linux, macOS and Windows.
const LIBRARY_NAMES: [&str; 3] = ["libaf.so", "libaf.dylib", "af.dll"];

/// Sets `cfg(arrayfire_linked)` when the `arrayfire` feature is on and `libaf` is found.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(arrayfire_linked)");
    println!("cargo::rerun-if-env-changed=AF_PATH");

    if env::var_os("CARGO_FEATURE_ARRAYFIRE").is_none() {
        return;
    }

    if library_directories()
        .iter()
        .any(|directory| has_library(directory))
    {
        println!("cargo::rustc-cfg=arrayfire_linked");
    } else {
        println!(
            "cargo::warning=ArrayFire (libaf) not found under AF_PATH, /opt/arrayfire, \
             /usr/local/lib or /usr/lib: the tests, benchmarks and examples skip the device runs"
        );
    }
}

/// Returns the directories the build script of the `arrayfire` crate searches, in its order.
fn library_directories() -> Vec<PathBuf> {
    let root =
        env::var_os("AF_PATH").map_or_else(|| PathBuf::from("/opt/arrayfire"), PathBuf::from);

    vec![
        root.join("lib"),
        root.join("lib64"),
        PathBuf::from("/usr/local/lib"),
        PathBuf::from("/usr/lib"),
    ]
}

/// Returns `true` if `directory` holds the unified ArrayFire library.
fn has_library(directory: &Path) -> bool {
    LIBRARY_NAMES
        .iter()
        .any(|name| directory.join(name).exists())
}
