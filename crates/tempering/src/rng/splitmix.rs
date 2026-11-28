//! The `SplitMix64` generator, used to expand small seeds.

use core::convert::Infallible;

use rand_core::TryRng;

/// The `SplitMix64` generator of Steele, Lea and Flood.
///
/// A 64-bit counter that advances by the golden-ratio increment, followed by a mixing
/// function. Every seed is valid and every 64-bit value is produced exactly once per period
/// of 2^64. Its main purpose here is to turn one `u64` seed into the larger state of a
/// xoshiro generator; it is also a fine generator for tests.
///
/// # Output definition
///
/// - `next_u64`: one step of the algorithm.
/// - `next_u32`: the upper 32 bits of one `next_u64`.
/// - `fill_bytes`: successive `next_u64` values in little-endian byte order; a final partial
///   chunk uses the low-order bytes of one more value.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct SplitMix64 {
    /// The counter. Advanced before each output.
    state: u64,
}

impl SplitMix64 {
    /// The increment of the counter: 2^64 divided by the golden ratio, made odd.
    const INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;

    /// Creates a generator from a seed. Every seed is valid.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the counter and returns the mixed value.
    pub const fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(Self::INCREMENT);

        let mut word = self.state;
        word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        word ^ (word >> 31)
    }
}

impl TryRng for SplitMix64 {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(upper_word(self.next()))
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        Ok(self.next())
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        fill_from_u64(dst, || self.next());

        Ok(())
    }
}

/// Returns the upper 32 bits of `word`.
pub(super) const fn upper_word(word: u64) -> u32 {
    (word >> 32) as u32
}

/// Fills `dst` with successive 64-bit values in little-endian byte order.
///
/// A final chunk shorter than eight bytes takes the low-order bytes of one more value.
pub(super) fn fill_from_u64(dst: &mut [u8], mut next: impl FnMut() -> u64) {
    for chunk in dst.chunks_mut(8) {
        let bytes = next().to_le_bytes();

        for (target, source) in chunk.iter_mut().zip(bytes) {
            *target = source;
        }
    }
}

#[cfg(test)]
mod tests {
    use rand_core::Rng;

    use super::SplitMix64;

    /// The first outputs for seed zero match the published reference values.
    #[test]
    fn matches_the_reference_stream() {
        let mut rng = SplitMix64::new(0);

        assert_eq!(rng.next(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(rng.next(), 0x06C4_5D18_8009_454F);
    }

    /// The narrow output is the upper half of the wide one, and bytes are little-endian.
    #[test]
    fn derived_outputs_follow_their_definition() {
        let wide = SplitMix64::new(9).next();

        assert_eq!(u64::from(SplitMix64::new(9).next_u32()), wide >> 32);

        let mut bytes = [0_u8; 11];
        SplitMix64::new(9).fill_bytes(&mut bytes);
        let mut second = SplitMix64::new(9);
        let _ = second.next();

        assert_eq!(bytes[..8], wide.to_le_bytes());
        assert_eq!(bytes[8..], second.next().to_le_bytes()[..3]);
    }
}
