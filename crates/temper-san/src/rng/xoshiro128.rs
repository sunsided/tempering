//! The xoshiro128++ generator.

use core::convert::Infallible;

use rand_core::{SeedableRng, TryRng};

use super::SplitMix64;
use super::splitmix::upper_word;

/// The xoshiro128++ generator of Blackman and Vigna, version 1.0.
///
/// The 32-bit sibling of [`Xoshiro256PlusPlus`](super::Xoshiro256PlusPlus): 128 bits of
/// state, a period of 2^128 - 1, and nothing but 32-bit additions, shifts, rotations and
/// exclusive-ors. It needs no multiplier and no 64-bit arithmetic, which suits a Cortex-M0.
/// A given seed produces the same stream on every target.
///
/// # Output definition
///
/// - `next_u32`: one step of the algorithm.
/// - `next_u64`: two steps; the first is the low half, the second the high half.
/// - `fill_bytes`: successive `next_u32` values in little-endian byte order; a final partial
///   chunk uses the low-order bytes of one more value.
///
/// For the same state, `next_u32` agrees with the authors' C reference implementation and
/// with the `rand_xoshiro` crate, and so do `next_u64` and
/// [`seed_from_u64`](Self::seed_from_u64) with the latter.
///
/// # Examples
///
/// ```
/// use rand_core::Rng;
/// use temper_san::rng::Xoshiro128PlusPlus;
///
/// let mut rng = Xoshiro128PlusPlus::seed_from_u64(42);
/// let first = rng.next_u32();
///
/// assert_eq!(Xoshiro128PlusPlus::seed_from_u64(42).next_u32(), first);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xoshiro128PlusPlus {
    /// The four state words. Never all zero, which the recurrence could not leave.
    state: [u32; 4],
}

impl Xoshiro128PlusPlus {
    /// The jump polynomial: advances the state by 2^64 steps.
    const JUMP: [u32; 4] = [0x8764_000B, 0xF542_D2D3, 0x6FA0_35C3, 0x77F2_DB5B];

    /// Creates a generator from a 64-bit seed. Every seed is valid.
    ///
    /// The state is filled with two outputs of [`SplitMix64`], each split into its low and
    /// then its high half. Seeds that differ in a single bit give unrelated streams.
    ///
    /// This runs 64-bit multiplications, once. In a firmware, call it in a `const` item to
    /// have the compiler do the work.
    #[must_use]
    pub const fn seed_from_u64(seed: u64) -> Self {
        let mut expander = SplitMix64::new(seed);
        let first = expander.next();
        let second = expander.next();

        Self {
            state: [
                lower_word(first),
                upper_word(first),
                lower_word(second),
                upper_word(second),
            ],
        }
    }

    /// Creates a generator from its four state words.
    ///
    /// An all-zero state is the one invalid state of the generator; it is replaced by
    /// `seed_from_u64(0)`.
    #[must_use]
    pub const fn from_state(state: [u32; 4]) -> Self {
        if state[0] | state[1] | state[2] | state[3] == 0 {
            return Self::seed_from_u64(0);
        }

        Self { state }
    }

    /// Returns the four state words, for saving a run and resuming it later.
    #[must_use]
    pub const fn state(&self) -> [u32; 4] {
        self.state
    }

    /// Advances the state by one step and returns the output.
    pub const fn next(&mut self) -> u32 {
        let [s0, _, _, s3] = self.state;
        let output = s0.wrapping_add(s3).rotate_left(7).wrapping_add(s0);

        self.advance();

        output
    }

    /// Advances the state by 2^64 steps.
    ///
    /// Equivalent to that many calls of [`next`](Self::next), at the cost of 128. Use it to
    /// derive non-overlapping streams: clone the generator, jump the clone, hand it to the
    /// next replica, and repeat. That yields up to 2^64 streams of 2^64 values each.
    pub const fn jump(&mut self) {
        let mut jumped = [0_u32; 4];
        let mut word = 0;

        while word < Self::JUMP.len() {
            let mut bit = 0;

            while bit < u32::BITS {
                if Self::JUMP[word] & (1 << bit) != 0 {
                    jumped[0] ^= self.state[0];
                    jumped[1] ^= self.state[1];
                    jumped[2] ^= self.state[2];
                    jumped[3] ^= self.state[3];
                }

                self.advance();
                bit += 1;
            }

            word += 1;
        }

        self.state = jumped;
    }

    /// Splits this generator into `N` generators with non-overlapping streams.
    ///
    /// Stream zero continues from the current state and each following stream is one
    /// [`jump`](Self::jump) further, 2^64 steps apart. This is how every rung of a
    /// [`ParallelTempering`](crate::ParallelTempering) run gets a stream of its own from a
    /// single seed.
    #[must_use]
    pub fn streams<const N: usize>(mut self) -> [Self; N] {
        core::array::from_fn(|_| {
            let stream = self.clone();
            self.jump();

            stream
        })
    }

    /// Applies the linear state transition once.
    const fn advance(&mut self) {
        let [mut s0, mut s1, mut s2, mut s3] = self.state;
        let shifted = s1 << 9;

        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= shifted;
        s3 = s3.rotate_left(11);

        self.state = [s0, s1, s2, s3];
    }
}

impl TryRng for Xoshiro128PlusPlus {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok(self.next())
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        let low = u64::from(self.next());
        let high = u64::from(self.next());

        Ok((high << 32) | low)
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dst.chunks_mut(4) {
            let bytes = self.next().to_le_bytes();

            for (target, source) in chunk.iter_mut().zip(bytes) {
                *target = source;
            }
        }

        Ok(())
    }
}

impl SeedableRng for Xoshiro128PlusPlus {
    type Seed = [u8; 16];

    /// Reads the four state words from the seed in little-endian byte order.
    ///
    /// An all-zero seed is replaced as described at [`from_state`](Self::from_state).
    fn from_seed(seed: [u8; 16]) -> Self {
        let mut state = [0_u32; 4];

        for (word, chunk) in state.iter_mut().zip(seed.chunks_exact(4)) {
            let mut bytes = [0; 4];
            bytes.copy_from_slice(chunk);
            *word = u32::from_le_bytes(bytes);
        }

        Self::from_state(state)
    }

    fn seed_from_u64(seed: u64) -> Self {
        Self::seed_from_u64(seed)
    }
}

/// Returns the lower 32 bits of `word`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "taking the low word is the purpose of this function"
)]
const fn lower_word(word: u64) -> u32 {
    word as u32
}

#[cfg(test)]
mod tests {
    use rand_core::{Rng, SeedableRng};

    use super::Xoshiro128PlusPlus;

    /// The stream for the state `[1, 2, 3, 4]` matches the reference implementation.
    #[test]
    fn matches_the_reference_stream() {
        let mut rng = Xoshiro128PlusPlus::from_state([1, 2, 3, 4]);
        let expected = [
            641,
            1_573_767,
            3_222_811_527,
            3_517_856_514,
            836_907_274,
            4_247_214_768,
            3_867_114_732,
            1_355_841_295,
            495_546_011,
            621_204_420,
        ];

        for value in expected {
            assert_eq!(rng.next(), value);
        }
    }

    /// Byte seeds are little-endian words, and the all-zero state is replaced.
    #[test]
    fn byte_seeds_are_little_endian_words() {
        let mut seed = [0_u8; 16];
        seed[0] = 1;
        seed[4] = 2;
        seed[8] = 3;
        seed[12] = 4;

        assert_eq!(Xoshiro128PlusPlus::from_seed(seed).state(), [1, 2, 3, 4]);
        assert_eq!(
            Xoshiro128PlusPlus::from_seed([0; 16]),
            Xoshiro128PlusPlus::seed_from_u64(0)
        );
    }

    /// A `u64` seed fills the state with the halves of two `SplitMix64` outputs.
    #[test]
    fn seeds_through_splitmix() {
        let rng = Xoshiro128PlusPlus::seed_from_u64(0);

        assert_eq!(
            rng.state(),
            [0x7B1D_CDAF, 0xE220_A839, 0xA1B9_65F4, 0x6E78_9E6A]
        );
        assert_eq!(rng, <Xoshiro128PlusPlus as SeedableRng>::seed_from_u64(0));

        let mut seeded = Xoshiro128PlusPlus::seed_from_u64(42);
        assert_eq!(seeded.next(), 2_643_743_425);
        assert_eq!(seeded.next_u64(), 7_010_035_954_874_963_008);
    }

    /// The wide output is two narrow ones, low half first.
    #[test]
    fn wide_output_is_low_half_first() {
        let mut narrow = Xoshiro128PlusPlus::seed_from_u64(5);
        let low = u64::from(narrow.next());
        let high = u64::from(narrow.next());

        assert_eq!(
            Xoshiro128PlusPlus::seed_from_u64(5).next_u64(),
            (high << 32) | low
        );
    }

    /// A jump lands on the state the reference implementation reaches.
    #[test]
    fn jump_matches_the_reference() {
        let mut rng = Xoshiro128PlusPlus::from_state([1, 2, 3, 4]);
        rng.jump();

        assert_eq!(rng.state(), JUMPED_STATE);
    }

    /// State after one jump from `[1, 2, 3, 4]`, from the reference implementation.
    const JUMPED_STATE: [u32; 4] = [2_843_103_750, 2_038_079_848, 1_533_207_345, 44_816_753];
}
