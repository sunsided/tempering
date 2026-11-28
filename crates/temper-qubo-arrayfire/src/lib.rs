//! Spike: the energies of many `temper_san::qubo` replicas at once, on ArrayFire.
//!
//! Parallel tempering and restarts of simulated annealing run many replicas of one QUBO
//! model. On the CPU, `temper_san::qubo` evaluates each replica on its own, by walking sparse
//! rows. This crate asks whether a GPU can do a whole batch as one dense matrix product,
//! `H = B X + a`, with the replicas as the columns of `X`, and where that breaks even.
//!
//! ```mermaid
//! flowchart LR
//!     M["temper_san::qubo::Model"] --> C["Cpu: one row walk per replica"]
//!     M --> A["ArrayFire: one B X for the batch"]
//!     R[Replicas] --> C
//!     R --> A
//!     C --> O["fields + energies (f32)"]
//!     A --> O
//! ```
//!
//! - [`Replicas`]: the assignments of a batch, column-major, ready to upload.
//! - [`BatchEnergy`]: the interface, energies only or energies and all local fields.
//! - [`Cpu`]: the CPU path, the compressed rows of [`temper_san::qubo::Model`].
//! - `ArrayFire` (feature `arrayfire`): the dense batched path on any ArrayFire device.
//!
//! # Where it breaks even
//!
//! Measured on a 4-core Xeon with ArrayFire's CPU backend, transfers included; the full
//! tables are in `docs/arrayfire-spike.md` and the `break_even` example prints them:
//!
//! | model | variables | pairs per variable | ArrayFire faster from | gain at 128 replicas |
//! |---|---|---|---|---|
//! | 8×8 assignment | 64 | 14 | never (0.96× at 2048) | 0.8× |
//! | 16×16 assignment | 256 | 30 | about 32 replicas | 1.4× |
//! | 32×32 assignment | 1024 | 62 | about 8 replicas | 2.3× |
//! | fully coupled | 1024 | 1023 | 1 replica | 27× |
//!
//! Density decides: the dense product also pays for the pairs a sparse model does not
//! have. A device call has a fixed cost (about 0.45 ms on an OpenCL queue), so small
//! models stay on the CPU. And a sampler keeps its fields current flip by flip; a batched
//! full evaluation pays off where everything is refreshed at once: start states, resyncs,
//! restarts, whole batches of candidates.
//!
//! # The native library
//!
//! The `arrayfire` feature needs ArrayFire's unified library `libaf` to link, from
//! `$AF_PATH/lib`, `$AF_PATH/lib64`, `/usr/local/lib` or `/usr/lib` (`AF_PATH` defaults to
//! `/opt/arrayfire`). Without it the library still compiles, but binaries that call into
//! ArrayFire do not link. The build script of this crate checks for the library, so its
//! own tests, benchmarks and examples skip the device runs instead of failing; CI does
//! exactly that. On Debian or Ubuntu, `libarrayfire-unified-dev` and
//! `libarrayfire-cpu-dev` provide a CPU backend; point `AF_PATH` at a directory whose
//! `lib` holds `libaf.so`, and run `cargo clean -p arrayfire` after changing it, because
//! the build script of the `arrayfire` crate does not watch `AF_PATH`.
//!
//! Nothing else in the workspace depends on this crate, and the core crates stay
//! `no_std` without it. It needs the standard library and allocates.
//!
//! # Examples
//!
//! Backends are interchangeable behind [`BatchEnergy`]:
//!
//! ```
//! use planning_qubo::assignment;
//! use temper_san::qubo::Model;
//! use temper_qubo_arrayfire::{BatchEnergy, Cpu, Replicas};
//!
//! /// Returns the lowest energy of the batch.
//! fn lowest(backend: &mut impl BatchEnergy, replicas: &Replicas) -> f32 {
//!     let mut energies = vec![0.0; replicas.count()];
//!     backend.energies(replicas, &mut energies);
//!
//!     energies.into_iter().fold(f32::INFINITY, f32::min)
//! }
//!
//! let costs = [[4, 1], [2, 3]];
//! let encoding = assignment::encode(&costs, &[1, 1], 11)?;
//! let model = Model::from(encoding.problem().qubo());
//!
//! // Task 0 to agent 1 and task 1 to agent 0, then everything at once.
//! let replicas = Replicas::from_bits(4, [&[false, true, true, false][..], &[true; 4][..]]);
//! assert_eq!(lowest(&mut Cpu::new(&model), &replicas), 3.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]

mod batch;
mod cpu;
#[cfg(feature = "arrayfire")]
mod device;
mod replicas;

#[cfg(feature = "arrayfire")]
pub use arrayfire;
pub use batch::BatchEnergy;
pub use cpu::Cpu;
#[cfg(feature = "arrayfire")]
pub use device::ArrayFire;
pub use replicas::Replicas;
