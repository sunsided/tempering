//! A tiny random number generator that suits a microcontroller without a hardware multiplier.

use core::convert::Infallible;

use rand_core::TryRng;

/// Marsaglia's 32-bit xorshift generator with the shift triple (13, 17, 5).
///
/// Three shifts and three exclusive-ors per sample, four bytes of state and a period of
/// 2^32 - 1. The output is defined purely by 32-bit integer operations, which makes a run
/// reproducible on every target. It is good enough to drive an annealer and nothing else: do
/// not use it where unpredictability matters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XorShift32 {
    /// The current state. Never zero, because zero is a fixed point of the recurrence.
    state: u32,
}

impl XorShift32 {
    /// Replaces a zero seed, which the generator cannot leave.
    const ZERO_SEED_SUBSTITUTE: u32 = 0x9E37_79B9;

    /// Creates a generator from a seed. Zero is replaced by a fixed non-zero constant.
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        let state = if seed == 0 {
            Self::ZERO_SEED_SUBSTITUTE
        } else {
            seed
        };

        Self { state }
    }

    /// Advances the state and returns it.
    const fn next(&mut self) -> u32 {
        let mut word = self.state;
        word ^= word << 13;
        word ^= word >> 17;
        word ^= word << 5;
        self.state = word;

        word
    }
}

impl TryRng for XorShift32 {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(self.next())
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        let high = u64::from(self.next());
        let low = u64::from(self.next());

        Ok((high << 32) | low)
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dst.chunks_mut(4) {
            let bytes = self.next().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }

        Ok(())
    }
}
