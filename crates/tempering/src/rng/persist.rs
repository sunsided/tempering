//! `serde` support for the xoshiro generators: each is written as its state words.
//!
//! [`SplitMix64`](super::SplitMix64), whose every state is valid, derives its implementation.
//!
//! A checkpointed generator continues the exact stream it was saved from. An all-zero
//! xoshiro state cannot come from a running generator, so reading one is an error rather
//! than the silent replacement that [`Xoshiro256PlusPlus::from_state`] performs.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{Xoshiro128PlusPlus, Xoshiro256PlusPlus};

/// The message of the error for an all-zero xoshiro state.
const ZERO_STATE: &str = "an all-zero xoshiro state, which no running generator can have";

impl Serialize for Xoshiro256PlusPlus {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Xoshiro256PlusPlus {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = <[u64; 4]>::deserialize(deserializer)?;

        if state == [0; 4] {
            return Err(D::Error::custom(ZERO_STATE));
        }

        Ok(Self::from_state(state))
    }
}

impl Serialize for Xoshiro128PlusPlus {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.state().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Xoshiro128PlusPlus {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let state = <[u32; 4]>::deserialize(deserializer)?;

        if state == [0; 4] {
            return Err(D::Error::custom(ZERO_STATE));
        }

        Ok(Self::from_state(state))
    }
}

#[cfg(test)]
mod tests {
    use rand_core::Rng;

    use super::{Xoshiro128PlusPlus, Xoshiro256PlusPlus};
    use crate::rng::SplitMix64;

    /// Writes `value` with postcard into a stack buffer and reads it back.
    fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
        let mut buffer = [0_u8; 64];
        let bytes = postcard::to_slice(value, &mut buffer).expect("64 bytes hold a state");

        postcard::from_bytes(bytes).expect("a state written by postcard reads back")
    }

    /// A restored generator continues the stream of the saved one.
    #[test]
    fn restored_generators_continue_the_stream() {
        let mut wide = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut narrow = Xoshiro128PlusPlus::seed_from_u64(7);
        let _ = (wide.next_u64(), narrow.next_u32());

        let mut wide_copy = round_trip(&wide);
        let mut narrow_copy = round_trip(&narrow);
        let mut mixer = SplitMix64::new(9);
        let _ = mixer.next();
        let mut mixer_copy = round_trip(&mixer);

        assert_eq!(wide_copy.next_u64(), wide.next_u64());
        assert_eq!(narrow_copy.next_u32(), narrow.next_u32());
        assert_eq!(mixer_copy.next(), mixer.next());
    }

    /// An all-zero xoshiro state is refused instead of being replaced.
    #[test]
    fn an_all_zero_state_is_refused() {
        let mut buffer = [0_u8; 64];
        let bytes = postcard::to_slice(&[0_u64; 4], &mut buffer).expect("fits");

        assert!(postcard::from_bytes::<Xoshiro256PlusPlus>(bytes).is_err());
    }
}
