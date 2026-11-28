//! `serde` support for arrays whose length is a const generic parameter.
//!
//! `serde` implements its traits for arrays of up to 32 elements of a concrete length only.
//! The fields of [`ParallelTempering`](crate::ParallelTempering) and
//! [`Lexicographic`](crate::Lexicographic) are `[T; N]` for any `N`, so they use these
//! functions through `#[serde(with = "crate::serde_array")]`. The format is the same as
//! `serde`'s own for fixed-size arrays: a tuple of `N` elements. Reading needs no allocation.

use core::fmt;
use core::marker::PhantomData;

use serde::de::{Error as _, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Writes `array` as a tuple of `N` elements.
///
/// # Errors
///
/// Returns the serializer's error if writing an element fails.
pub fn serialize<S, T, const N: usize>(array: &[T; N], serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
    T: Serialize,
{
    let mut tuple = serializer.serialize_tuple(N)?;

    for element in array {
        tuple.serialize_element(element)?;
    }

    tuple.end()
}

/// Reads a tuple of exactly `N` elements into an array.
///
/// # Errors
///
/// Returns the deserializer's error if an element cannot be read or the input holds fewer
/// than `N` elements.
pub fn deserialize<'de, D, T, const N: usize>(deserializer: D) -> Result<[T; N], D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserializer.deserialize_tuple(N, ArrayVisitor(PhantomData))
}

/// The visitor that collects `N` elements of type `T`.
struct ArrayVisitor<T, const N: usize>(PhantomData<[T; N]>);

impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for ArrayVisitor<T, N> {
    type Value = [T; N];

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "an array of {N} elements")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut slots: [Option<T>; N] = core::array::from_fn(|_| None);

        for (index, slot) in slots.iter_mut().enumerate() {
            *slot = Some(
                seq.next_element()?
                    .ok_or_else(|| A::Error::invalid_length(index, &self))?,
            );
        }

        Ok(slots.map(|slot| slot.expect("every slot was filled by the loop above")))
    }
}
