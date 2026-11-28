//! Integration tests of `tempering-qubo-arrayfire`.

mod cpu;
#[cfg(arrayfire_linked)]
mod device;
mod replicas;
mod support;
