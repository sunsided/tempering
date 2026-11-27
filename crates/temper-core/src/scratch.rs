//! Contracts for caller-provided scratch memory.
//!
//! Solvers in this family never allocate. Anything they need beyond their own fixed-size
//! state is borrowed from the caller, checked for size up front, and handed back untouched in
//! ownership when the call returns.

use crate::Error;

/// A caller-provided buffer whose capacity a solver can check before it starts.
///
/// Implemented for slices, arrays and [`Scratch`]. Solver-specific workspaces (for example a
/// set of conjugate-gradient vectors) implement it so that a solver can compare the capacity
/// against its requirement with [`ensure_capacity`] and fail early instead of mid-run.
pub trait Workspace {
    /// Number of elements the workspace can hold.
    fn capacity(&self) -> usize;
}

impl<T> Workspace for [T] {
    fn capacity(&self) -> usize {
        self.len()
    }
}

impl<T, const N: usize> Workspace for [T; N] {
    fn capacity(&self) -> usize {
        N
    }
}

/// Checks that a workspace of `provided` elements satisfies a need of `required` elements.
///
/// # Errors
///
/// Returns [`Error::WorkspaceTooSmall`] with both numbers if `provided < required`.
pub const fn ensure_capacity(required: usize, provided: usize) -> Result<(), Error> {
    if provided < required {
        return Err(Error::WorkspaceTooSmall { required, provided });
    }

    Ok(())
}

/// A borrowed buffer that hands out disjoint sub-slices front to back.
///
/// `Scratch` is the allocation-free replacement for temporary vectors: the caller owns one
/// buffer, and a solver carves the pieces it needs out of it. Each [`take`](Self::take)
/// consumes the scratch and returns the rest, so the borrow checker proves that the pieces
/// never overlap. Contents are whatever the caller left in the buffer; nothing is cleared.
///
/// # Examples
///
/// ```
/// use temper_core::{Error, Scratch, Workspace};
///
/// let mut buffer = [0.0_f32; 8];
/// let scratch = Scratch::new(&mut buffer);
///
/// let (residual, scratch) = scratch.take(3)?;
/// let (direction, scratch) = scratch.take(3)?;
///
/// assert_eq!((residual.len(), direction.len()), (3, 3));
/// assert_eq!(scratch.capacity(), 2);
/// assert!(scratch.take(3).is_err());
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug)]
pub struct Scratch<'a, T> {
    /// The part of the caller's buffer that has not been handed out yet.
    free: &'a mut [T],
}

impl<'a, T> Scratch<'a, T> {
    /// Wraps a caller-owned buffer.
    #[must_use]
    pub const fn new(buffer: &'a mut [T]) -> Self {
        Self { free: buffer }
    }

    /// Splits `len` elements off the front and returns them with the remaining scratch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::WorkspaceTooSmall`] if fewer than `len` elements are left.
    pub fn take(self, len: usize) -> Result<(&'a mut [T], Self), Error> {
        let provided = self.free.len();

        let Some((taken, free)) = self.free.split_at_mut_checked(len) else {
            return Err(Error::WorkspaceTooSmall {
                required: len,
                provided,
            });
        };

        Ok((taken, Self { free }))
    }

    /// Returns everything that is left as one slice.
    #[must_use]
    pub const fn into_rest(self) -> &'a mut [T] {
        self.free
    }
}

impl<T> Workspace for Scratch<'_, T> {
    fn capacity(&self) -> usize {
        self.free.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{Scratch, Workspace, ensure_capacity};
    use crate::Error;

    /// Pieces taken from one scratch are disjoint and cover the buffer in order.
    #[test]
    fn take_hands_out_disjoint_pieces_in_order() {
        let mut buffer = [0_u8; 5];
        let scratch = Scratch::new(&mut buffer);

        let (first, scratch) = scratch.take(2).unwrap();
        let (second, scratch) = scratch.take(3).unwrap();
        first.fill(1);
        second.fill(2);

        assert_eq!(scratch.capacity(), 0);
        assert_eq!(buffer, [1, 1, 2, 2, 2]);
    }

    /// An oversized request reports what was asked for and what was left.
    #[test]
    fn oversized_take_reports_both_sizes() {
        let mut buffer = [0_u16; 4];
        let (_, scratch) = Scratch::new(&mut buffer).take(1).unwrap();

        let error = scratch.take(4).unwrap_err();

        assert_eq!(
            error,
            Error::WorkspaceTooSmall {
                required: 4,
                provided: 3
            }
        );
    }

    /// Taking zero elements always succeeds, even from an empty scratch.
    #[test]
    fn empty_take_succeeds_on_empty_scratch() {
        let mut buffer: [f64; 0] = [];
        let (taken, rest) = Scratch::new(&mut buffer).take(0).unwrap();

        assert!(taken.is_empty());
        assert!(rest.into_rest().is_empty());
    }

    /// The capacity check accepts an exact fit and rejects anything smaller.
    #[test]
    fn ensure_capacity_accepts_exact_fit_only_from_above() {
        assert!(ensure_capacity(3, 3).is_ok());
        assert!(ensure_capacity(0, 0).is_ok());
        assert!(ensure_capacity(4, 3).is_err());
    }

    /// Arrays and slices report their length as capacity.
    #[test]
    fn arrays_and_slices_are_workspaces() {
        let array = [0_i32; 7];

        assert_eq!(array.capacity(), 7);
        assert_eq!(array[..2].capacity(), 2);
    }
}
