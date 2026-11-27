//! The xoshiro256++ generator.

use core::convert::Infallible;

use rand_core::{SeedableRng, TryRng};

use super::SplitMix64;
use super::splitmix::{fill_from_u64, upper_word};

/// The xoshiro256++ generator of Blackman and Vigna, version 1.0.
///
/// An all-purpose generator with 256 bits of state and a period of 2^256 - 1. Its output is
/// defined by 64-bit additions, shifts, rotations and exclusive-ors, so a given seed
/// produces the same stream on every target. This is the generator to reach for when a run
/// must replay bit for bit on another machine.
///
/// On a 32-bit microcontroller, [`Xoshiro128PlusPlus`](super::Xoshiro128PlusPlus) does the
/// same job with 32-bit operations.
///
/// # Output definition
///
/// - `next_u64`: one step of the algorithm.
/// - `next_u32`: the upper 32 bits of one `next_u64`.
/// - `fill_bytes`: successive `next_u64` values in little-endian byte order; a final partial
///   chunk uses the low-order bytes of one more value.
///
/// For the same state, `next_u64` agrees with the authors' C reference implementation and
/// with the `rand_xoshiro` crate, and so does [`seed_from_u64`](Self::seed_from_u64).
///
/// # Examples
///
/// ```
/// use rand_core::Rng;
/// use temper_san::rng::Xoshiro256PlusPlus;
///
/// let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
/// let first = rng.next_u64();
///
/// assert_eq!(Xoshiro256PlusPlus::seed_from_u64(42).next_u64(), first);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    /// The four state words. Never all zero, which the recurrence could not leave.
    state: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// The jump polynomial: advances the state by 2^128 steps.
    const JUMP: [u64; 4] = [
        0x180E_C6D3_3CFD_0ABA,
        0xD5A6_1266_F0C9_392C,
        0xA958_2618_E03F_C9AA,
        0x39AB_DC45_29B1_661C,
    ];

    /// Creates a generator from a 64-bit seed. Every seed is valid.
    ///
    /// The state is filled with four outputs of [`SplitMix64`], as the authors recommend.
    /// Seeds that differ in a single bit give unrelated streams.
    #[must_use]
    pub const fn seed_from_u64(seed: u64) -> Self {
        let mut expander = SplitMix64::new(seed);
        let mut state = [0; 4];
        let mut index = 0;

        while index < state.len() {
            state[index] = expander.next();
            index += 1;
        }

        Self { state }
    }

    /// Creates a generator from its four state words.
    ///
    /// An all-zero state is the one invalid state of the generator; it is replaced by
    /// `seed_from_u64(0)`.
    #[must_use]
    pub const fn from_state(state: [u64; 4]) -> Self {
        if state[0] | state[1] | state[2] | state[3] == 0 {
            return Self::seed_from_u64(0);
        }

        Self { state }
    }

    /// Returns the four state words, for saving a run and resuming it later.
    #[must_use]
    pub const fn state(&self) -> [u64; 4] {
        self.state
    }

    /// Advances the state by one step and returns the output.
    pub const fn next(&mut self) -> u64 {
        let [s0, _, _, s3] = self.state;
        let output = s0.wrapping_add(s3).rotate_left(23).wrapping_add(s0);

        self.advance();

        output
    }

    /// Advances the state by 2^128 steps.
    ///
    /// Equivalent to that many calls of [`next`](Self::next), at the cost of 256. Use it to
    /// derive non-overlapping streams: clone the generator, jump the clone, hand it to the
    /// next replica, and repeat. That yields up to 2^128 streams of 2^128 values each.
    pub const fn jump(&mut self) {
        let mut jumped = [0_u64; 4];
        let mut word = 0;

        while word < Self::JUMP.len() {
            let mut bit = 0;

            while bit < u64::BITS {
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
    /// [`jump`](Self::jump) further, 2^128 steps apart. This is how every rung of a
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
        let shifted = s1 << 17;

        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= shifted;
        s3 = s3.rotate_left(45);

        self.state = [s0, s1, s2, s3];
    }
}

impl TryRng for Xoshiro256PlusPlus {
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

impl SeedableRng for Xoshiro256PlusPlus {
    type Seed = [u8; 32];

    /// Reads the four state words from the seed in little-endian byte order.
    ///
    /// An all-zero seed is replaced as described at [`from_state`](Self::from_state).
    fn from_seed(seed: [u8; 32]) -> Self {
        let mut state = [0_u64; 4];

        for (word, chunk) in state.iter_mut().zip(seed.chunks_exact(8)) {
            let mut bytes = [0; 8];
            bytes.copy_from_slice(chunk);
            *word = u64::from_le_bytes(bytes);
        }

        Self::from_state(state)
    }

    fn seed_from_u64(seed: u64) -> Self {
        Self::seed_from_u64(seed)
    }
}

#[cfg(test)]
mod tests {
    use rand_core::{Rng, SeedableRng};

    use super::Xoshiro256PlusPlus;

    /// The stream for the state `[1, 2, 3, 4]` matches the reference implementation.
    #[test]
    fn matches_the_reference_stream() {
        let mut rng = Xoshiro256PlusPlus::from_state([1, 2, 3, 4]);
        let expected = [
            41_943_041,
            58_720_359,
            3_588_806_011_781_223,
            3_591_011_842_654_386,
            9_228_616_714_210_784_205,
            9_973_669_472_204_895_162,
            14_011_001_112_246_962_877,
            12_406_186_145_184_390_807,
            15_849_039_046_786_891_736,
            10_450_023_813_501_588_000,
        ];

        for value in expected {
            assert_eq!(rng.next(), value);
        }
    }

    /// Seeding from a `u64` expands it with `SplitMix64`, through either entry point.
    #[test]
    fn seeds_through_splitmix() {
        let inherent = Xoshiro256PlusPlus::seed_from_u64(0);
        let through_trait = <Xoshiro256PlusPlus as SeedableRng>::seed_from_u64(0);

        assert_eq!(inherent, through_trait);
        assert_eq!(inherent.state()[0], 0xE220_A839_7B1D_CDAF);
        assert_eq!(inherent.state()[1], 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(
            Xoshiro256PlusPlus::seed_from_u64(42).next(),
            15_021_278_609_987_233_951
        );
    }

    /// Byte seeds are little-endian words, and the all-zero state is replaced.
    #[test]
    fn byte_seeds_are_little_endian_words() {
        let mut seed = [0_u8; 32];
        seed[0] = 1;
        seed[8] = 2;
        seed[16] = 3;
        seed[24] = 4;

        assert_eq!(Xoshiro256PlusPlus::from_seed(seed).state(), [1, 2, 3, 4]);
        assert_eq!(
            Xoshiro256PlusPlus::from_seed([0; 32]),
            Xoshiro256PlusPlus::seed_from_u64(0)
        );
    }

    /// The narrow output is the upper half of the wide one.
    #[test]
    fn narrow_output_is_the_upper_half() {
        let wide = Xoshiro256PlusPlus::seed_from_u64(5).next();

        assert_eq!(
            u64::from(Xoshiro256PlusPlus::seed_from_u64(5).next_u32()),
            wide >> 32
        );
    }

    /// A jump lands on the state the reference implementation reaches.
    #[test]
    fn jump_matches_the_reference() {
        let mut rng = Xoshiro256PlusPlus::from_state([1, 2, 3, 4]);
        rng.jump();

        assert_eq!(rng.state(), JUMPED_STATE);
    }

    /// State after one jump from `[1, 2, 3, 4]`, from the reference implementation.
    const JUMPED_STATE: [u64; 4] = [
        10_122_426_448_480_695_249,
        8_079_205_330_032_121_950,
        7_289_065_458_748_526_725,
        9_477_464_255_293_849_680,
    ];
}
