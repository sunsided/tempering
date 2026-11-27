//! The operator of a Dirichlet problem, for any underlying linear operator.

use super::{LinearOperator, split_scratch};
use crate::boundary::DofMask;
use crate::{Error, Scalar, ensure_len};

/// A linear operator restricted to the free degrees of freedom of a [`DofMask`].
///
/// With `P` the projection that zeroes constrained entries, the wrapped operator is
/// `P A P + (I - P)`: the original operator on the free block and the identity on the
/// constrained block. It never looks at matrix rows, so it works for matrix-free operators,
/// and it is symmetric positive definite whenever the free block of `A` is.
///
/// Solving a problem with prescribed values `g` takes three steps:
///
/// 1. [`constrain_rhs`](Self::constrain_rhs) turns the load vector `b` into
///    `P (b - A g) + (I - P) g`.
/// 2. A solver solves the constrained operator against that right-hand side.
/// 3. The solution holds `g` on the constrained entries and the unknowns on the free ones.
///
/// # Examples
///
/// ```
/// use temper_fem_core::boundary::DofMask;
/// use temper_fem_core::operator::{Constrained, LinearOperator};
/// use temper_fem_core::Error;
///
/// /// The 1D Laplacian stencil `[-1, 2, -1]` on three nodes.
/// struct Laplacian;
///
/// impl LinearOperator<f64> for Laplacian {
///     fn dim(&self) -> usize {
///         3
///     }
///
///     fn apply(&self, x: &[f64], out: &mut [f64], _: &mut [f64]) -> Result<(), Error> {
///         out[0] = 2.0 * x[0] - x[1];
///         out[1] = 2.0 * x[1] - x[0] - x[2];
///         out[2] = 2.0 * x[2] - x[1];
///         Ok(())
///     }
/// }
///
/// let flags = [true, false, true];
/// let operator = Constrained::new(Laplacian, DofMask::new(&flags))?;
/// let mut scratch = [0.0; 6];
///
/// // Prescribe 1 at the left end and 3 at the right end, with no load.
/// let mut rhs = [0.0; 3];
/// operator.constrain_rhs(&[1.0, 0.0, 3.0], &mut rhs, &mut scratch)?;
/// assert_eq!(rhs, [1.0, 4.0, 3.0]);
///
/// // The middle equation is now 2 x = 4: the solution is the straight line 1, 2, 3.
/// let mut product = [0.0; 3];
/// operator.apply(&[1.0, 2.0, 3.0], &mut product, &mut scratch)?;
/// assert_eq!(product, rhs);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Constrained<'a, A> {
    /// The unconstrained operator.
    inner: A,
    /// The constrained degrees of freedom. As long as the operator.
    mask: DofMask<'a>,
}

impl<'a, A> Constrained<'a, A> {
    /// Combines an operator with the mask of its constrained degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if the mask does not cover exactly
    /// [`LinearOperator::dim`] degrees of freedom.
    pub fn new<S>(inner: A, mask: DofMask<'a>) -> Result<Self, Error>
    where
        A: LinearOperator<S>,
    {
        ensure_len(inner.dim(), mask.len())?;

        Ok(Self { inner, mask })
    }

    /// The unconstrained operator.
    pub const fn inner(&self) -> &A {
        &self.inner
    }

    /// The mask of constrained degrees of freedom.
    pub const fn mask(&self) -> DofMask<'a> {
        self.mask
    }

    /// Number of scratch entries [`constrain_rhs`](Self::constrain_rhs) needs: two vectors
    /// plus the scratch of the wrapped operator.
    pub fn rhs_scratch_len<S>(&self) -> usize
    where
        A: LinearOperator<S>,
    {
        2 * self.inner.dim() + self.inner.scratch_len()
    }

    /// Rewrites the load vector `rhs` in place into the right-hand side of the constrained
    /// system: `P (rhs - A g) + (I - P) g`, with `g` the constrained entries of
    /// `prescribed`.
    ///
    /// The free entries of `prescribed` are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `prescribed` or `rhs` does not match the
    /// operator, an [`Error::Core`] workspace error if `scratch` has fewer than
    /// [`rhs_scratch_len`](Self::rhs_scratch_len) entries, and any error of the wrapped
    /// operator. `rhs` is unchanged when an error is returned.
    pub fn constrain_rhs<S>(
        &self,
        prescribed: &[S],
        rhs: &mut [S],
        scratch: &mut [S],
    ) -> Result<(), Error>
    where
        S: Scalar,
        A: LinearOperator<S>,
    {
        let dim = self.inner.dim();
        ensure_len(dim, prescribed.len())?;
        ensure_len(dim, rhs.len())?;

        let (lifted, scratch) = split_scratch(scratch, dim)?;
        let (product, scratch) = split_scratch(scratch, dim)?;

        lifted.fill(S::ZERO);
        self.mask.impose(prescribed, lifted)?;
        self.inner.apply(lifted, product, scratch)?;

        for (index, (entry, &coupling)) in rhs.iter_mut().zip(&*product).enumerate() {
            *entry = if self.mask.is_constrained(index) {
                prescribed[index]
            } else {
                *entry - coupling
            };
        }

        Ok(())
    }
}

impl<S, A> LinearOperator<S> for Constrained<'_, A>
where
    S: Scalar,
    A: LinearOperator<S>,
{
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn scratch_len(&self) -> usize {
        self.inner.dim() + self.inner.scratch_len()
    }

    fn apply(&self, x: &[S], out: &mut [S], scratch: &mut [S]) -> Result<(), Error> {
        let dim = self.inner.dim();
        ensure_len(dim, x.len())?;
        ensure_len(dim, out.len())?;

        let (projected, scratch) = split_scratch(scratch, dim)?;

        projected.copy_from_slice(x);
        self.mask.zero_constrained(projected)?;
        self.inner.apply(projected, out, scratch)?;
        self.mask.impose(x, out)
    }
}

#[cfg(test)]
mod tests {
    use super::Constrained;
    use crate::Error;
    use crate::boundary::DofMask;
    use crate::operator::LinearOperator;
    use crate::testing::assert_all_close;

    /// A dense symmetric 4 x 4 test operator that also exercises operator scratch.
    struct Dense;

    impl Dense {
        /// The matrix: symmetric, diagonally dominant, with every entry non-zero.
        const MATRIX: [[f64; 4]; 4] = [
            [10.0, 1.0, 2.0, 3.0],
            [1.0, 11.0, 4.0, 5.0],
            [2.0, 4.0, 12.0, 6.0],
            [3.0, 5.0, 6.0, 13.0],
        ];
    }

    impl LinearOperator<f64> for Dense {
        fn dim(&self) -> usize {
            4
        }

        fn scratch_len(&self) -> usize {
            1
        }

        fn apply(&self, x: &[f64], out: &mut [f64], scratch: &mut [f64]) -> Result<(), Error> {
            assert!(!scratch.is_empty(), "the declared scratch is passed on");

            for (entry, row) in out.iter_mut().zip(Self::MATRIX) {
                *entry = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }

            Ok(())
        }
    }

    /// Flags constraining the second and fourth degree of freedom.
    const FLAGS: [bool; 4] = [false, true, false, true];

    /// Builds the constrained test operator.
    fn operator() -> Constrained<'static, Dense> {
        Constrained::new(Dense, DofMask::new(&FLAGS)).unwrap()
    }

    /// The free block is the original operator, the constrained block the identity, and
    /// the coupling blocks are gone.
    #[test]
    fn apply_is_block_diagonal() {
        let operator = operator();
        let mut scratch = [0.0; 5];
        let mut out = [0.0; 4];

        operator
            .apply(&[1.0, 7.0, -1.0, 9.0], &mut out, &mut scratch)
            .unwrap();

        assert_eq!(operator.scratch_len(), 5);
        assert_all_close(&out, &[8.0, 7.0, -10.0, 9.0], 0.0);
    }

    /// The right-hand side moves the prescribed values to the load of the free equations.
    #[test]
    fn constrain_rhs_lifts_prescribed_values() {
        let operator = operator();
        let mut scratch = [0.0; 9];
        let mut rhs = [100.0, 200.0, 300.0, 400.0];

        operator
            .constrain_rhs(&[55.0, 2.0, 66.0, -1.0], &mut rhs, &mut scratch)
            .unwrap();

        assert_eq!(operator.rhs_scratch_len(), 9);
        assert_all_close(&rhs, &[101.0, 2.0, 298.0, -1.0], 0.0);
    }

    /// Solving the constrained system reproduces the solution of the original one: if
    /// `b = A x`, then `x` satisfies the constrained system with `g = x`.
    #[test]
    fn exact_solution_satisfies_the_constrained_system() {
        let operator = operator();
        let solution = [0.5, -2.0, 1.5, 4.0];
        let mut scratch = [0.0; 9];
        let mut rhs = [0.0; 4];
        let mut product = [0.0; 4];

        Dense.apply(&solution, &mut rhs, &mut scratch[..1]).unwrap();
        operator
            .constrain_rhs(&solution, &mut rhs, &mut scratch)
            .unwrap();
        operator
            .apply(&solution, &mut product, &mut scratch[..5])
            .unwrap();

        assert_all_close(&product, &rhs, 1e-13);
    }

    /// Mismatched lengths and short scratch are reported, and the right-hand side survives.
    #[test]
    fn invalid_inputs_are_reported() {
        let operator = operator();
        let short_flags = [false; 3];
        let mut rhs = [1.0, 2.0, 3.0, 4.0];
        let too_small = Err(Error::Core(temper_core::Error::WorkspaceTooSmall {
            required: 4,
            provided: 3,
        }));

        assert!(matches!(
            Constrained::new(Dense, DofMask::new(&short_flags)),
            Err(Error::DimensionMismatch {
                expected: 4,
                provided: 3
            })
        ));
        assert_eq!(
            operator.apply(&[0.0; 4], &mut [0.0; 4], &mut [0.0; 3]),
            too_small
        );
        assert_eq!(
            operator.constrain_rhs(&[0.0; 4], &mut rhs, &mut [0.0; 3]),
            too_small
        );
        assert!(
            operator
                .apply(&[0.0; 3], &mut [0.0; 4], &mut [0.0; 5])
                .is_err()
        );
        assert_all_close(&rhs, &[1.0, 2.0, 3.0, 4.0], 0.0);
    }
}
