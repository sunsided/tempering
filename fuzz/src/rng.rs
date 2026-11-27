//! A random number generator that replays fuzzer-chosen words.

use core::convert::Infallible;

use rand_core::TryRng;

/// Replays a list of words, then continues with a counter.
///
/// The fuzzer controls every "random" decision of a run through the list, which lets it
/// steer an annealer into rare branches that a seeded generator reaches once in 2^32 draws.
/// The counter keeps the stream going when the list runs out, so a short input still drives
/// a long run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay<'a> {
    /// The words to hand out first.
    words: &'a [u64],
    /// Number of words handed out so far.
    drawn: u64,
}

impl<'a> Replay<'a> {
    /// Creates a generator that starts with `words`.
    #[must_use]
    pub const fn new(words: &'a [u64]) -> Self {
        Self { words, drawn: 0 }
    }

    /// Returns the next word: from the list while it lasts, then a scrambled counter.
    fn next_word(&mut self) -> u64 {
        let position = self.drawn;
        self.drawn += 1;

        usize::try_from(position)
            .ok()
            .and_then(|index| self.words.get(index).copied())
            .unwrap_or_else(|| position.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }
}

impl TryRng for Replay<'_> {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(u32::try_from(self.next_word() >> 32).expect("a 64-bit word shifted by 32 fits"))
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        Ok(self.next_word())
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_word().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }

        Ok(())
    }
}
