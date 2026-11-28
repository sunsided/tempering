# Verification beyond the test suite

Unit, property and replay tests run on every pull request. The checks below are too slow for
that, so the [nightly workflow](../.github/workflows/nightly.yml) runs them, and each has a
task for running it locally.

| Check | Task | Nightly job | Tool |
|---|---|---|---|
| Kani proofs | `task verify:kani` | `kani (<crate>)` | [Kani](https://model-checking.github.io/kani/) 0.68 |
| Fuzzing | `task fuzz` | `fuzz (<target>)`, 10 minutes each | [cargo-fuzz](https://rust-fuzz.github.io/book/cargo-fuzz.html) |
| Mutation testing | `task test:mutants` | `mutants` | [cargo-mutants](https://mutants.rs/) |
| Miri | `task verify:miri` | `miri` | [Miri](https://github.com/rust-lang/miri) |
| Benchmark regressions | `task bench:regression` | `benchmark regressions (24 hours)` | Criterion |

## Kani proofs

Each proven crate has a `proofs` module that only `cargo kani` compiles (`#[cfg(kani)]`). A
harness states a property for every input of a bounded size, so a counterexample is a real
bug, not an unlucky seed.

| Crate | What is proven |
|---|---|
| `temper-core` | A charge deducts exactly the limited counter or changes nothing; a sequence of charges never adds up to more than the budget; the zero cost always fits; cost addition saturates; `Scratch::take` partitions its buffer. |
| `temper-san` | On a ring of three spins with any couplings and any work prices: apply then undo restores the state, the cached delta equals the full energy difference for every move, the maintained energy follows two moves, rollback restores the state. A hill climber and threshold accepting never spend more than a budget of any kind with up to two units, and the energy the annealer tracks matches the state; two budget slices of up to one unit each spend no more than the slices, and a proposal left pending by one is not lost. The threshold rule matches its definition for every delta and threshold. |
| `temper-san` (integer acceptance) | The fixed-point comparisons never overflow, for all inputs; they equal the 128-bit products (operands bounded, see below); the table logarithm stays in its table and is exact for powers of two; the `-ln u` sample stays within its bound; improving moves are accepted and frozen worsening moves rejected without a draw; worsening moves draw exactly once; the Hastings rule is total and never accepts an irreversible move. |
| `temper-san` (factor graphs) | On a graph with four two-valued variables and three factors with any weights, including a factor that repeats a variable, swaps whose ends share a factor, and a variable no factor mentions: the delta of every assignment and swap equals the full energy difference; apply then undo restores the values; work counts each affected factor once. |
| `femto` (mesh, boundary, index) | A mesh view accepts exactly the in-range connectivities; vertex lookup, gather and scatter stay in bounds for every accepted mesh and every vector length; boundary masks touch only matching vectors; index conversions are checked. |
| `femto` (CSR) | For three rows and up to four entries: CSR validation never indexes out of bounds; every accepted matrix is read, multiplied and written in bounds, with ascending in-range columns. |

Three limits of the solver shaped the harnesses:

- **Multiplications.** Proving that two different multiplier circuits agree is the hard case
  for a SAT solver. The proofs that the split 64-by-32-bit comparisons equal the 128-bit
  product bound the temperature to 36 bits and the factor to 8 bits. That still crosses the
  32-bit split and covers every sign and carry case; the unit tests check the full range at
  chosen points. Overflow freedom is proven for the full range. The harness that the
  corrected rule with equal probabilities is the plain rule did not finish in ten minutes
  even with bounded operands, so that property stays a unit test.
- **Energies of the test problems** are written as sums of chosen terms rather than
  products of symbolic values (a spin product becomes a choice of sign), for the same
  reason. Domains are as small as still makes each case appear; the slowest harnesses take
  about eight minutes, a crate at most about fifteen.
- **Sorting.** The CSR pattern builder sorts its rows. Neither symbolic connectivity nor
  fixed connectivity in buffers of symbolic length finished within an hour, so the builder
  is fuzzed (`pattern` target) instead of proven.

## Fuzz targets

The fuzz crate in `fuzz/` is a workspace of its own, because it needs a nightly compiler.
Every target takes structured input and checks properties that hold for any input.

| Target | Input | Checks |
|---|---|---|
| `mesh` | malformed connectivity, any coordinates and vector lengths | accepted meshes are read and written in bounds; accepted cells have finite geometry; matrix-free products report length mismatches |
| `element` | degenerate, tiny, huge and non-finite simplices, any material constants | accepted cells have a finite positive measure and finite gradients; every kernel runs on them; accepted materials are stable |
| `csr` | arbitrary CSR arrays, vectors, entries and budgets | accepted matrices are read and written in bounds; CG on them, positive definite or not, stays within its budget |
| `pattern` | arbitrary connectivity, node counts, components and buffer sizes | built patterns pass validation and couple every pair of degrees of freedom that share a cell; assembly fits them |
| `acceptance` | energies, temperatures and probabilities as raw bits, random words | every rule answers or reports an error; improving symmetric moves are accepted; frozen worsening moves rejected; the rule objects agree with the free functions; schedules keep their promises |
| `annealer` | a ring problem, claimed proposal probabilities, budget slices of any counter | no slice is overdrawn; the tracked energy matches the state; slicing a step or evaluation budget does not change the run |

`cargo +nightly fuzz run <target>` runs one target until it finds something;
`task fuzz FUZZ_TIME=600` runs all of them for ten minutes each.

### Bugs the fuzzers found

1. **Tiny cells passed the degeneracy check with infinite gradients** (`element`). An `f32`
   triangle with sides of `8.4e-21` has a well-shaped geometry but a subnormal area, and
   `1 / det` overflows to infinity. The criterion is scale-invariant, so it let the cell
   through, and every kernel then worked with infinite gradients. Construction now also
   rejects cells whose reciprocal measure overflows; regression tests in `tri3.rs` and
   `tet4.rs`.
2. **`log_acceptance` returned NaN for valid input** (`acceptance`). When `delta / T`
   overflowed to `-∞` and the proposal correction overflowed to `+∞`, the sum was NaN, which
   the documentation rules out ("edge cases are defined rather than left to floating-point
   accidents"). An infinite energy term now decides on its own; regression test in
   `accept.rs`. Finite sums are unchanged, so the replay fixtures still match bit for bit.

## Mutation testing

`.cargo/mutants.toml` limits cargo-mutants to acceptance logic, delta energies and element
matrices, as the plan asked: `accept.rs`, `acceptance.rs`, `energy.rs`, the integer
acceptance, the factor graph, the QUBO state, the femto elements, kernels and materials.

The first run left 31 of 435 viable mutants alive. Tests now kill all of them except four,
which are listed in `exclude_re` with the reason each cannot change behavior. The tests added
for the others pin boundaries the existing tests missed: a sample exactly equal to the
acceptance ratio, a frozen tie whose sample equals the Hastings correction, a degenerate
triangle exactly at the bound, the material checks one condition at a time, and the bit
layout of `QuboState::randomize`. The last run, which includes the isoparametric elements and facets from main: 499 caught,
0 missed, 152 unviable.

## Miri

`task verify:miri` runs the library unit tests of `temper-core`, `temper-san` and `femto`
under Miri with strict provenance, skipping the `moves`, `methods` and `live` modules of
`temper-san` and the `dynamics`, `xpbd` and `pd` modules of `femto`: the run covers the
annealing kernel, the factor graphs, the element kernels and the linear solvers. All
crates forbid `unsafe`, so this checks the dependencies and the standard library paths the
crates use, plus arithmetic overflow in debug builds. Property tests run with four cases,
because Miri is about a thousand times slower than native code. It takes about twenty
minutes.

## Benchmark regressions

`scripts/bench-regression.sh [BASE]` builds the base commit in a temporary worktree,
measures every Criterion benchmark of the workspace there, then measures the working tree
against it on the same machine. A benchmark that got slower by more than 10 % with
statistical significance is reported, written to the job summary and fails the job. The
nightly job compares with the last commit older than 24 hours. Benchmarks the base does not
have yet are measured but not compared.

The benchmarks: `dungeon_incremental` and `rectangle_packing` (proposal evaluation and
annealing), `temper_san::qubo` (sampler throughput) and `fem_validation` (element matrices,
assembly, operator products and complete solves).
