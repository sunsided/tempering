# embedded_fixed

Simulated annealing on a Cortex-M0, in two static 24-byte buffers and without an allocator.

The firmware assigns 24 tasks to four time slots. The energy penalizes load peaks (the sum of
squared slot loads) and conflicts (64 per pair of tasks that must not share a slot but does).
A move puts one task into another slot; its energy change is computed in constant time from
per-slot caches.

## Expected outcome

Starting with every task in slot zero (energy 14400), the run with the fixed seed reaches the
global optimum after 416 proposals: no conflicts and a load of 28 in every slot, energy 3136.

```text
$ cargo run -p embedded-fixed
proposals      1024
accepted       370 (42 uphill)
final energy   3136
best energy    3136 (after step 416)
peak load      28
conflicts      0
digest         0xc4bb032f
slot 0  load  28  tasks 2 6 8 13 19
slot 1  load  28  tasks 0 10 14 16 22
slot 2  load  28  tasks 1 4 11 12 15 18 20
slot 3  load  28  tasks 3 5 7 9 17 21 23
matches the golden outcome
```

## What is checked

| Claim | Check |
|---|---|
| Builds for `thumbv6m-none-eabi` | `cargo build -p embedded-fixed --target thumbv6m-none-eabi` |
| No allocator in the final ELF | `./check-firmware.sh elf` greps the symbol table |
| No panic-formatting dependency | same script: no `core::fmt` and no `core::panicking` symbol |
| No floating point in the final ELF | same script: no soft-float routine and no `libm` function |
| 512 and 1024 proposals are deterministic | `cargo test -p embedded-fixed` compares against `GOLDEN_512` and `GOLDEN_1024` |
| The target computes what the host computes | `./check-firmware.sh qemu` runs the firmware on an emulated Cortex-M0; it exits with 0 only if its outcome equals `GOLDEN_1024` |
| The constant-time delta is right | property tests against the full-energy oracle `Timetable::full_energy` |

The release image is about 5.4 KB of code and 48 bytes of RAM for the two buffers, plus stack.

The golden outcome contains a checksum over the annealer's counters, its `i32` energies and
the whole assignment after every tick of 32 proposals. One different decision
anywhere in the run changes it.

## Layout

- `src/tasks.rs`: the instance, task loads and conflict pairs.
- `src/timetable.rs`: the problem, `ReversibleProblem` and `Snapshot` on borrowed buffers.
- `src/proposal.rs`, `src/rng.rs`: one random word per proposal, from a 32-bit xorshift.
- `src/run.rs`: the tick loop and the outcome.
- `src/firmware.rs`: reset entry, `static mut` buffers through `cortex-m-rt`, panic handler.
- `src/host.rs`: the same run as a command-line report.
- `memory.x`: the nRF51822 of the BBC micro:bit v1. Change it for another board.

Semihosting is behind the `semihosting` feature and only used for the QEMU run. The image
that is checked for symbols is built without it.

## Findings for the kernel

**The image has no panic path, but only because the example avoids indexing.** `temper-san`
contributes no panic in a release build. The first version of the timetable used plain array
indexing; its bounds checks pulled `core::fmt` into the image through
`panic_bounds_check` (about 3 KB). The timetable now funnels every index through
`Timetable::resolve`. Debug builds still contain overflow checks and therefore formatting
code, so the symbol check runs on the release profile.

**Integer energies removed floating point from the image.** The first version handed its
integer energies to the annealer as `f32`, the only kind of energy the kernel accepted. On a
Cortex-M0 that cost about 1.9 KB of soft-float routines plus `logf`, and per proposal an
integer-to-float conversion, a software division and, for uphill moves, a software logarithm.
The kernel now anneals `i32` and `i64` energies with a fixed-point temperature and an
acceptance test made of integer multiplications and one table lookup. The image shrank from
7.2 KB to 5.2 KB, and identity between host and target holds by construction instead of
through correctly rounded IEEE 754 operations.

The integer run takes the same path as the `f32` run did: every counter of the two golden
outcomes is unchanged. Only the digests were recorded anew, because the energies are now
folded into them as integers instead of as `f32` bit patterns.

**`Snapshot` no longer needs a double reference.** The problem names the storage,
`type Snapshot = [u8; 24]`, and `Annealer::with_checkpoint` accepts the storage or a mutable
borrow of it, so the `&'static mut` buffer of the firmware is passed as it is.
