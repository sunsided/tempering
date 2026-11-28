//! The work vectors of the conjugate gradient solver, carved from one caller buffer.

use crate::Error;
use crate::operator::LinearOperator;
use tempering_core::Scratch;

use crate::solve::preconditioner::Preconditioner;

/// Work memory for one [`ConjugateGradient`](crate::solve::ConjugateGradient) solve.
///
/// The workspace borrows a single buffer from the caller and splits it into the residual,
/// the search direction, the operator product, the preconditioned residual (unless the
/// preconditioner is the identity) and the operator's own scratch.
///
/// Between two calls of [`advance`](crate::solve::ConjugateGradient::advance) the workspace holds
/// the state of the iteration. Keep it, untouched, for as long as the solve is to be
/// resumed.
#[derive(Debug)]
pub struct Workspace<'a, S> {
    /// The residual `b - A x`.
    pub(crate) residual: &'a mut [S],
    /// The current search direction.
    pub(crate) direction: &'a mut [S],
    /// The operator applied to the search direction.
    pub(crate) product: &'a mut [S],
    /// The preconditioned residual. Empty when the preconditioner is the identity.
    pub(crate) preconditioned: &'a mut [S],
    /// Scratch handed to the operator on every application.
    pub(crate) scratch: &'a mut [S],
}

impl<'a, S> Workspace<'a, S> {
    /// Returns the buffer length a solve needs: three vectors of `dim` entries, a fourth
    /// if `preconditioned`, plus `operator_scratch` entries.
    #[must_use]
    pub const fn required_len(dim: usize, preconditioned: bool, operator_scratch: usize) -> usize {
        let vectors = if preconditioned { 4 } else { 3 };

        vectors * dim + operator_scratch
    }

    /// Splits `buffer` into the work vectors of a solve with `dim` unknowns.
    ///
    /// The contents of the buffer do not matter. Entries beyond
    /// [`required_len`](Self::required_len) are left unused.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if the
    /// buffer is shorter than [`required_len`](Self::required_len).
    pub fn new(
        buffer: &'a mut [S],
        dim: usize,
        preconditioned: bool,
        operator_scratch: usize,
    ) -> Result<Self, Error> {
        let required = Self::required_len(dim, preconditioned, operator_scratch);
        tempering_core::ensure_capacity(required, buffer.len())?;

        let scratch = Scratch::new(buffer);
        let (residual, scratch) = scratch.take(dim)?;
        let (direction, scratch) = scratch.take(dim)?;
        let (product, scratch) = scratch.take(dim)?;
        let (preconditioned, scratch) = scratch.take(if preconditioned { dim } else { 0 })?;
        let (scratch, _) = scratch.take(operator_scratch)?;

        Ok(Self {
            residual,
            direction,
            product,
            preconditioned,
            scratch,
        })
    }

    /// Splits `buffer` for a solve of `operator` with `preconditioner`, reading the sizes
    /// off the two.
    ///
    /// # Errors
    ///
    /// Returns [`tempering_core::Error::WorkspaceTooSmall`], wrapped in [`Error::Core`], if the
    /// buffer is too short.
    pub fn for_solve<A, M>(
        buffer: &'a mut [S],
        operator: &A,
        _preconditioner: &M,
    ) -> Result<Self, Error>
    where
        A: LinearOperator<S>,
        M: Preconditioner<S>,
    {
        Self::new(
            buffer,
            operator.dim(),
            !M::IS_IDENTITY,
            operator.scratch_len(),
        )
    }

    /// Number of unknowns the workspace was sized for.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.residual.len()
    }

    /// The current residual vector `b - A x` of the solve that uses this workspace.
    ///
    /// Meaningful once [`advance`](crate::solve::ConjugateGradient::advance) has run.
    #[must_use]
    pub const fn residual(&self) -> &[S] {
        self.residual
    }
}

impl<S> tempering_core::Workspace for Workspace<'_, S> {
    fn capacity(&self) -> usize {
        self.residual.len()
            + self.direction.len()
            + self.product.len()
            + self.preconditioned.len()
            + self.scratch.len()
    }
}

#[cfg(test)]
mod tests {
    use crate::Error;
    use tempering_core::Workspace as _;

    use super::Workspace;

    /// The buffer is split into the documented pieces.
    #[test]
    fn buffer_is_split_into_work_vectors() {
        let mut buffer = [0.0_f32; 20];

        let plain = Workspace::new(&mut buffer, 5, false, 2).unwrap();
        assert_eq!(
            (plain.dim(), plain.preconditioned.len(), plain.scratch.len()),
            (5, 0, 2)
        );
        assert_eq!(plain.capacity(), 17);

        let preconditioned = Workspace::new(&mut buffer, 5, true, 0).unwrap();
        assert_eq!(preconditioned.preconditioned.len(), 5);
        assert_eq!(preconditioned.capacity(), 20);
    }

    /// A short buffer is reported with the required length.
    #[test]
    fn short_buffer_is_reported() {
        let mut buffer = [0.0_f64; 16];

        assert_eq!(Workspace::<f64>::required_len(5, false, 2), 17);
        assert_eq!(
            Workspace::new(&mut buffer, 5, false, 2).err(),
            Some(Error::Core(tempering_core::Error::WorkspaceTooSmall {
                required: 17,
                provided: 16
            }))
        );
    }
}
