//! Provides the memory layout and linker script arguments for bare-metal ARM builds.
//!
//! Hosted targets need nothing from this script. Keeping the linker arguments here, instead of
//! in a `.cargo/config.toml`, means `cargo build --target thumbv6m-none-eabi` works from the
//! workspace root without affecting any other crate.

use std::path::PathBuf;
use std::{env, fs};

/// Emits the linker setup when building firmware, and nothing otherwise.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=memory.x");

    if is_bare_metal_arm() {
        provide_memory_layout();
        println!("cargo:rustc-link-arg-bins=-Tlink.x");
    }
}

/// Returns `true` if the crate is being compiled for an ARM target without an operating system.
fn is_bare_metal_arm() -> bool {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    arch == "arm" && os == "none"
}

/// Copies `memory.x` to where the `link.x` script of `cortex-m-rt` finds it.
fn provide_memory_layout() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));

    fs::copy("memory.x", out_dir.join("memory.x")).expect("memory.x is copied to OUT_DIR");
    println!("cargo:rustc-link-search={}", out_dir.display());
}
