//! A running checksum over the observable state of a run.

/// The 32-bit FNV-1a hash, fed incrementally.
///
/// It condenses a whole run into four bytes that a microcontroller can compare against a
/// constant, without storing a trace. It detects divergence; it is not cryptographic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fnv1a {
    /// The hash of everything written so far.
    hash: u32,
}

impl Fnv1a {
    /// The hash of the empty input.
    const OFFSET_BASIS: u32 = 0x811C_9DC5;

    /// The multiplier applied after every byte.
    const PRIME: u32 = 0x0100_0193;

    /// Creates a hasher that has seen no input.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hash: Self::OFFSET_BASIS,
        }
    }

    /// Feeds `bytes` into the hash, in order.
    pub fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.hash = (self.hash ^ u32::from(byte)).wrapping_mul(Self::PRIME);
        }
    }

    /// Feeds a 32-bit word in little-endian byte order, independent of the target.
    pub fn write_u32(&mut self, word: u32) {
        self.write(&word.to_le_bytes());
    }

    /// Feeds a 64-bit word in little-endian byte order, independent of the target.
    pub fn write_u64(&mut self, word: u64) {
        self.write(&word.to_le_bytes());
    }

    /// Returns the hash of everything written so far.
    #[must_use]
    pub const fn finish(&self) -> u32 {
        self.hash
    }
}

impl Default for Fnv1a {
    fn default() -> Self {
        Self::new()
    }
}
