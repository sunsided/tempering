//! The bare-metal front end: static buffers, one run, one verdict.

use core::panic::PanicInfo;

use cortex_m_rt::entry;
use embedded_fixed::{GOLDEN_1024, SEED, TASKS, anneal};

/// Whether the run on this device reproduced the recorded outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// The outcome equals [`GOLDEN_1024`] bit for bit.
    Reproduced,
    /// The outcome differs, or the annealer reported an error.
    Diverged,
}

/// Runs the golden run once after reset and reports the verdict.
///
/// The two `static mut` buffers are the statically provided working memory. `cortex-m-rt`
/// hands them to this function as `&'static mut` references exactly once, which is why no
/// `unsafe` is needed here.
#[entry]
fn main() -> ! {
    static mut STATE: [u8; TASKS] = [0; TASKS];
    static mut BEST: [u8; TASKS] = [0; TASKS];

    // Hide the seed from the optimizer so that the run happens on the device, not in rustc.
    let seed = core::hint::black_box(SEED);

    let verdict = match anneal(STATE, BEST, seed, GOLDEN_1024.steps) {
        Ok(outcome) if outcome == GOLDEN_1024 => Verdict::Reproduced,
        _ => Verdict::Diverged,
    };

    conclude(verdict)
}

/// Ends the program with the verdict as the exit status of the debugger or emulator.
#[cfg(feature = "semihosting")]
fn conclude(verdict: Verdict) -> ! {
    semihosting::process::exit(match verdict {
        Verdict::Reproduced => 0,
        Verdict::Diverged => 1,
    })
}

/// Keeps the verdict observable for a debugger and idles.
///
/// A real firmware would act on the best timetable here; on a board, this is where a status
/// LED would be switched.
#[cfg(not(feature = "semihosting"))]
fn conclude(verdict: Verdict) -> ! {
    core::hint::black_box(verdict);

    idle()
}

/// Spins forever.
fn idle() -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Halts on a panic without formatting the message.
///
/// Ignoring the [`PanicInfo`] is what keeps `core::fmt` out of the image.
#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    idle()
}
