//! The node state projective dynamics integrates, and the workspace of a step.

use crate::{Error, Scalar, ensure_len};

use crate::pd::Vec3;

/// Positions, velocities and masses of the nodes, borrowed from the caller.
#[derive(Debug)]
pub struct Nodes<'a, S> {
    /// Positions, in metres.
    pub(crate) positions: &'a mut [Vec3<S>],
    /// Velocities, in metres per second.
    pub(crate) velocities: &'a mut [Vec3<S>],
    /// Masses, in kilograms. Positive: the global matrix needs them to be definite. Hold
    /// nodes in place with [`Pin`](crate::pd::Pin)s instead of infinite masses.
    pub(crate) masses: &'a [S],
}

impl<'a, S: Scalar> Nodes<'a, S> {
    /// Combines the three per-node slices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if the slices differ in length and a wrapped
    /// [`InvalidParameter`](tempering_core::Error::InvalidParameter) if a mass is not
    /// positive and finite.
    pub fn new(
        positions: &'a mut [Vec3<S>],
        velocities: &'a mut [Vec3<S>],
        masses: &'a [S],
    ) -> Result<Self, Error> {
        ensure_len(positions.len(), velocities.len())?;
        ensure_len(positions.len(), masses.len())?;

        if !masses.iter().all(|m| m.is_finite() && *m > S::ZERO) {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(Self {
            positions,
            velocities,
            masses,
        })
    }

    /// Number of nodes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `true` if there are no nodes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The positions.
    #[must_use]
    pub const fn positions(&self) -> &[Vec3<S>] {
        self.positions
    }

    /// The velocities.
    #[must_use]
    pub const fn velocities(&self) -> &[Vec3<S>] {
        self.velocities
    }

    /// The masses.
    #[must_use]
    pub const fn masses(&self) -> &[S] {
        self.masses
    }
}

/// Memory for one step of [`Pd`](crate::pd::Pd), carved from two caller buffers.
///
/// `vectors` needs [`vectors_len`](Self::vectors_len) entries and `scalars`
/// [`scalars_len`](Self::scalars_len). Contents on entry do not matter.
#[derive(Debug)]
pub struct Workspace<'a, S> {
    /// The inverse diagonal of the Jacobi preconditioner.
    pub(crate) diagonal: &'a mut [S],
    /// Everything else.
    pub(crate) buffers: Buffers<'a, S>,
}

/// The work vectors of a step other than the preconditioner's diagonal, which the
/// preconditioner borrows for the whole step.
#[derive(Debug)]
pub(crate) struct Buffers<'a, S> {
    /// The inertial target `s = x + h v + h^2 g`.
    pub(crate) inertial: &'a mut [Vec3<S>],
    /// Positions at the start of the step.
    pub(crate) start: &'a mut [Vec3<S>],
    /// The right-hand side of the global step.
    pub(crate) rhs: &'a mut [Vec3<S>],
    /// One coordinate of the iterate.
    pub(crate) coordinate: &'a mut [S],
    /// One coordinate of the right-hand side.
    pub(crate) coordinate_rhs: &'a mut [S],
    /// The conjugate gradient work vectors.
    pub(crate) linear: &'a mut [S],
}

impl<'a, S> Workspace<'a, S> {
    /// Entries of `vectors` a step on `nodes` nodes needs: three per node.
    #[must_use]
    pub const fn vectors_len(nodes: usize) -> usize {
        3 * nodes
    }

    /// Entries of `scalars` a step on `nodes` nodes needs: seven per node.
    #[must_use]
    pub const fn scalars_len(nodes: usize) -> usize {
        7 * nodes
    }

    /// Splits the two buffers for a step on `nodes` nodes.
    ///
    /// # Errors
    ///
    /// Returns a wrapped [`WorkspaceTooSmall`](tempering_core::Error::WorkspaceTooSmall) if a
    /// buffer is too short.
    pub fn new(
        vectors: &'a mut [Vec3<S>],
        scalars: &'a mut [S],
        nodes: usize,
    ) -> Result<Self, Error> {
        tempering_core::ensure_capacity(Self::vectors_len(nodes), vectors.len())?;
        tempering_core::ensure_capacity(Self::scalars_len(nodes), scalars.len())?;

        let (inertial, rest) = vectors.split_at_mut(nodes);
        let (start, rest) = rest.split_at_mut(nodes);
        let (rhs, _) = rest.split_at_mut(nodes);
        let (coordinate, rest) = scalars.split_at_mut(nodes);
        let (coordinate_rhs, rest) = rest.split_at_mut(nodes);
        let (diagonal, rest) = rest.split_at_mut(nodes);
        let (linear, _) = rest.split_at_mut(4 * nodes);

        Ok(Self {
            diagonal,
            buffers: Buffers {
                inertial,
                start,
                rhs,
                coordinate,
                coordinate_rhs,
                linear,
            },
        })
    }

    /// Number of nodes the workspace was split for.
    #[must_use]
    pub const fn nodes(&self) -> usize {
        self.diagonal.len()
    }
}
