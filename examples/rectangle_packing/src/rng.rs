//! A small, portable random number generator, so that golden values hold on every target.

use core::convert::Infallible;

use rand_core::TryRng;

/// The `SplitMix64` generator.
///
/// Its output stream is defined purely by 64-bit integer arithmetic. Together with the
/// integer-valued energies of this example, that makes a run bit-identical on a desktop, in
/// WebAssembly and on a microcontroller. Use a stronger generator where statistical quality
/// matters more than a fixed stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    /// The Weyl sequence position.
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator from a seed. Every seed is valid.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }
}

impl TryRng for SplitMix64 {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        self.try_next_u64().map(|word| (word >> 32) as u32)
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);

        let mut word = self.state;
        word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        Ok(word ^ (word >> 31))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.try_next_u64()?.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }

        Ok(())
    }
}
