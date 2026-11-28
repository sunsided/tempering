//! Integration tests of `temper-qubo-arrayfire`.

mod cpu;
#[cfg(arrayfire_linked)]
mod device;
mod replicas;
mod support;
