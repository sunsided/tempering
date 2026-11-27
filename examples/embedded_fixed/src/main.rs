//! Runs the golden annealing run: as firmware on bare-metal ARM, as a report on a host.
//!
//! On a bare-metal ARM target this is a complete `no_std` firmware image. On every other
//! target it is a small command-line program that prints the same run, so that
//! `cargo run -p embedded-fixed` shows what the microcontroller computes.

#![cfg_attr(all(target_arch = "arm", target_os = "none"), no_std, no_main)]
#![forbid(unsafe_code)]

#[cfg(all(target_arch = "arm", target_os = "none"))]
mod firmware;
#[cfg(not(all(target_arch = "arm", target_os = "none")))]
mod host;

/// Prints the golden run on hosted targets. Firmware starts in `firmware::main` instead.
#[cfg(not(all(target_arch = "arm", target_os = "none")))]
fn main() -> std::process::ExitCode {
    host::report()
}
