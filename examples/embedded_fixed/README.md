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
digest         0x967e9276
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
| 512 and 1024 proposals are deterministic | `cargo test -p embedded-fixed` compares against `GOLDEN_512` and `GOLDEN_1024` |
| The target computes what the host computes | `./check-firmware.sh qemu` runs the firmware on an emulated Cortex-M0; it exits with 0 only if its outcome equals `GOLDEN_1024` |
| The constant-time delta is right | property tests against the full-energy oracle `Timetable::full_energy` |

The release image is about 7.2 KB of code and 48 bytes of RAM for the two buffers, plus stack.

The golden outcome contains a checksum over the annealer's counters, its `f32` energies as
raw bits and the whole assignment after every tick of 32 proposals. One different decision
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

**The image has no panic path, but only because the example avoids indexing.** `temper-sa`
contributes no panic in a release build. The first version of the timetable used plain array
indexing; its bounds checks pulled `core::fmt` into the image through
`panic_bounds_check` (about 3 KB). The timetable now funnels every index through
`Timetable::resolve`. Debug builds still contain overflow checks and therefore formatting
code, so the symbol check runs on the release profile.

**Integer energies would matter on this target.** The problem is integer-valued, but the
kernel accepts only `f32` and `f64` energies. On a Cortex-M0 that costs about 1.9 KB of
soft-float routines (a quarter of the image) plus `logf`, and per proposal an
integer-to-float conversion, a software division and, for uphill moves, a software logarithm.
The results are still bit-identical to the host, as the QEMU run shows, because only
correctly rounded IEEE 754 operations are left to the platform. An integer or fixed-point
energy type with a table-based acceptance test would remove floating point from the image and
make cross-target identity hold by construction.

**`Snapshot` with borrowed storage is slightly awkward.** With `Snapshot = &'a mut [u8; 24]`
the trait method receives `&mut &'a mut [u8; 24]`, which needs a clippy `expect`. It works,
and `Annealer::with_checkpoint` taking the storage by value fits `&'static mut` buffers well.
