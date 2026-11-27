//! Dirichlet boundary conditions as a mask over degrees of freedom.
//!
//! A [`DofMask`] says which entries of a solution vector are prescribed. It is plain data
//! and belongs to no solver: the [`Constrained`](crate::operator::Constrained) operator
//! turns it into a statement about a linear system, for assembled and matrix-free operators
//! alike.
//!
//! Neumann conditions and volume sources are not boundary *constraints* in this sense. They
//! are load vectors, computed by [`kernel::load`](crate::kernel::load), and only ever change
//! the right-hand side.

use crate::{Error, Scalar, ensure_len};

/// Marks the constrained (Dirichlet) degrees of freedom of a problem.
///
/// The mask borrows one `bool` per degree of freedom, `true` meaning "prescribed". For a
/// vector-valued problem with `D` components per node, the degree of freedom of node `n`
/// and component `i` is conventionally `n * D + i`; the mask itself does not care.
///
/// # Examples
///
/// ```
/// use temper_fem_core::boundary::DofMask;
///
/// let flags = [true, false, false, true];
/// let mask = DofMask::new(&flags);
/// let mut direction = [1.0_f32, 2.0, 3.0, 4.0];
///
/// mask.zero_constrained(&mut direction)?;
///
/// assert_eq!(direction, [0.0, 2.0, 3.0, 0.0]);
/// assert_eq!(mask.constrained_count(), 2);
/// # Ok::<(), temper_fem_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DofMask<'a> {
    /// One flag per degree of freedom; `true` marks a prescribed value.
    constrained: &'a [bool],
}

impl<'a> DofMask<'a> {
    /// Wraps a caller-owned slice of flags, `true` for each constrained degree of freedom.
    #[must_use]
    pub const fn new(constrained: &'a [bool]) -> Self {
        Self { constrained }
    }

    /// Number of degrees of freedom the mask covers.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.constrained.len()
    }

    /// Returns `true` if the mask covers no degrees of freedom.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.constrained.is_empty()
    }

    /// Returns `true` if the degree of freedom `index` is constrained.
    ///
    /// Indices past the end of the mask are reported as free.
    #[must_use]
    pub fn is_constrained(&self, index: usize) -> bool {
        self.constrained.get(index).copied().unwrap_or(false)
    }

    /// The flags the mask was built from.
    #[must_use]
    pub const fn flags(&self) -> &'a [bool] {
        self.constrained
    }

    /// Number of constrained degrees of freedom. Linear in the length of the mask.
    #[must_use]
    pub fn constrained_count(&self) -> usize {
        self.constrained.iter().filter(|&&flag| flag).count()
    }

    /// Sets the constrained entries of `vector` to zero and leaves the free ones alone.
    ///
    /// This is the projection onto the space of admissible variations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `vector` and the mask differ in length.
    pub fn zero_constrained<S: Scalar>(&self, vector: &mut [S]) -> Result<(), Error> {
        ensure_len(self.len(), vector.len())?;

        for (entry, _) in self.constrained_entries(vector) {
            *entry = S::ZERO;
        }

        Ok(())
    }

    /// Copies the constrained entries of `prescribed` into `vector` and leaves the free
    /// ones alone.
    ///
    /// Use it to make an initial guess satisfy the boundary values. The free entries of
    /// `prescribed` are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if either slice differs in length from the mask.
    pub fn impose<S: Scalar>(&self, prescribed: &[S], vector: &mut [S]) -> Result<(), Error> {
        ensure_len(self.len(), prescribed.len())?;
        ensure_len(self.len(), vector.len())?;

        for (entry, index) in self.constrained_entries(vector) {
            *entry = prescribed[index];
        }

        Ok(())
    }

    /// Iterates over the constrained entries of `vector` together with their indices.
    ///
    /// `vector` must have the length of the mask; shorter inputs are truncated.
    fn constrained_entries<'v, S>(
        &self,
        vector: &'v mut [S],
    ) -> impl Iterator<Item = (&'v mut S, usize)> + use<'v, 'a, S> {
        vector
            .iter_mut()
            .zip(self.constrained)
            .enumerate()
            .filter(|(_, (_, flag))| **flag)
            .map(|(index, (entry, _))| (entry, index))
    }
}

#[cfg(test)]
mod tests {
    use super::DofMask;
    use crate::Error;

    /// Flags used by the tests: the first and last of four entries are constrained.
    const FLAGS: [bool; 4] = [true, false, false, true];

    /// Queries report the flags, and indices past the end count as free.
    #[test]
    fn queries_reflect_the_flags() {
        let mask = DofMask::new(&FLAGS);

        assert_eq!(mask.len(), 4);
        assert!(!mask.is_empty());
        assert!(mask.is_constrained(0));
        assert!(!mask.is_constrained(1));
        assert!(!mask.is_constrained(17));
        assert_eq!(mask.constrained_count(), 2);
        assert!(DofMask::new(&[]).is_empty());
    }

    /// Imposing copies exactly the constrained entries.
    #[test]
    fn impose_copies_only_constrained_entries() {
        let mask = DofMask::new(&FLAGS);
        let mut vector = [1_i8, 2, 3, 4].map(f32::from);

        mask.impose(&[10.0, 20.0, 30.0, 40.0], &mut vector).unwrap();

        assert_eq!(
            vector.map(f32::to_bits),
            [10.0_f32, 2.0, 3.0, 40.0].map(f32::to_bits)
        );
    }

    /// Slices of the wrong length are rejected and left untouched.
    #[test]
    fn length_mismatch_is_reported() {
        let mask = DofMask::new(&FLAGS);
        let mut short = [1.0_f64; 3];
        let expected = Err(Error::DimensionMismatch {
            expected: 4,
            provided: 3,
        });

        assert_eq!(mask.zero_constrained(&mut short), expected);
        assert_eq!(mask.impose(&[0.0; 3], &mut [0.0; 4]), expected);
        assert_eq!(mask.impose(&[0.0; 4], &mut short), expected);
        assert_eq!(short.map(f64::to_bits), [1.0_f64; 3].map(f64::to_bits));
    }
}
