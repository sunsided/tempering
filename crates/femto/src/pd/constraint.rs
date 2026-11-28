//! The constraints of projective dynamics and their projections.
//!
//! Every constraint `i` has a weight `w_i`, a linear map `A_i` from node positions to a
//! small vector (an edge, a deformation gradient, a position), and a projection `P_i` onto
//! the set of values it would like that vector to have. It stores the energy
//! `w_i / 2 |A_i x - P_i(A_i x)|^2`.
//!
//! | Type | `A_i x` | Projection | Weight |
//! |---|---|---|---|
//! | [`Spring`] | `x_b - x_a` | rescale to the rest length | stiffness, N/m |
//! | [`Strain`] | deformation gradient `F` of a tetrahedron | nearest rotation (as-rigid-as-possible) | stiffness times rest volume, N m |
//! | [`Pin`] | `x_node` | the target point | stiffness, N/m |
//!
//! All three act on each coordinate of the positions in the same way, which is what keeps
//! the global system of [`Pd`](crate::pd::Pd) a scalar `n x n` matrix solved three times.

use crate::dynamics::tensor::{self, Mat3};
use crate::{Error, Scalar};

use crate::pd::Vec3;

/// A spring between two nodes that wants its rest length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spring<S> {
    /// The two nodes.
    pub nodes: [usize; 2],
    /// Rest length, in metres.
    pub rest: S,
    /// Stiffness, in newtons per metre. Positive.
    pub weight: S,
}

/// A tetrahedron that wants to be a rotated copy of its rest shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Strain<S> {
    /// The four nodes.
    pub nodes: [usize; 4],
    /// Coefficients of the deformation gradient: row `F[i]` is
    /// `sum_a coefficients[a] * x_a[i]`, componentwise over the three columns.
    pub coefficients: [Vec3<S>; 4],
    /// Stiffness times rest volume, in newton metres. Positive.
    pub weight: S,
}

/// A node held at a target point by a stiff zero-length spring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pin<S> {
    /// The node.
    pub node: usize,
    /// Where it is held, in metres.
    pub target: Vec3<S>,
    /// Stiffness, in newtons per metre. Positive.
    pub weight: S,
}

impl<S: Scalar> Spring<S> {
    /// A spring at the current distance of `a` and `b` in `positions`.
    ///
    /// # Panics
    ///
    /// Panics if `a` or `b` is not an index into `positions`.
    #[must_use]
    pub fn at_rest(positions: &[Vec3<S>], a: usize, b: usize, weight: S) -> Self {
        let edge = sub(positions[b], positions[a]);

        Self {
            nodes: [a, b],
            rest: dot(edge, edge).sqrt(),
            weight,
        }
    }

    /// The target edge vector: the current one rescaled to the rest length, or the current
    /// one unchanged if its length is zero.
    pub(crate) fn project(&self, edge: Vec3<S>) -> Vec3<S> {
        let length = dot(edge, edge).sqrt();

        if length <= S::EPSILON {
            return edge;
        }

        scale(edge, self.rest / length)
    }
}

impl<S: Scalar> Strain<S> {
    /// The strain constraint of the tetrahedron `nodes` at its shape in `positions`, with
    /// stiffness `stiffness` in pascals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] if the tetrahedron has no positive volume.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range for `positions`.
    pub fn at_rest(positions: &[Vec3<S>], nodes: [usize; 4], stiffness: S) -> Result<Self, Error> {
        let p = nodes.map(|index| positions[index]);
        let edges: Mat3<S> =
            core::array::from_fn(|i| core::array::from_fn(|k| p[k + 1][i] - p[0][i]));
        let volume = tensor::determinant(&edges) / S::from_f64(6.0);

        if volume <= S::ZERO || !volume.is_finite() {
            return Err(Error::DegenerateElement);
        }

        let inverse = tensor::inverse(&edges).ok_or(Error::DegenerateElement)?;
        let first = [
            -(inverse[0][0] + inverse[1][0] + inverse[2][0]),
            -(inverse[0][1] + inverse[1][1] + inverse[2][1]),
            -(inverse[0][2] + inverse[1][2] + inverse[2][2]),
        ];

        Ok(Self {
            nodes,
            coefficients: [first, inverse[0], inverse[1], inverse[2]],
            weight: stiffness * volume,
        })
    }

    /// The deformation gradient at `positions`.
    pub(crate) fn deformation(&self, positions: &[Vec3<S>]) -> Mat3<S> {
        core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                self.nodes
                    .iter()
                    .zip(&self.coefficients)
                    .fold(S::ZERO, |sum, (&node, c)| sum + c[j] * positions[node][i])
            })
        })
    }

    /// The rotation nearest to `f`, or the identity where `f` is inverted or singular and
    /// has no proper polar rotation. The identity pulls such an element back toward its
    /// rest orientation, which is the safe choice for a game.
    pub(crate) fn project(f: &Mat3<S>) -> Mat3<S> {
        tensor::polar_rotation(f).unwrap_or_else(tensor::identity)
    }
}

/// The constraints of a scene, borrowed from the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraints<'a, S> {
    /// Springs.
    pub springs: &'a [Spring<S>],
    /// Tetrahedral strain constraints.
    pub strains: &'a [Strain<S>],
    /// Pins.
    pub pins: &'a [Pin<S>],
}

impl<S: Scalar> Constraints<'_, S> {
    /// Number of constraints of all kinds; one sweep visits each once.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.springs.len() + self.strains.len() + self.pins.len()
    }

    /// Returns `true` if there is no constraint at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Checks indices and weights.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStructure`] for a node index of `nodes` or more and a
    /// wrapped [`InvalidParameter`](tempering_core::Error::InvalidParameter) for a weight
    /// that is not positive and finite.
    pub fn validate(&self, nodes: usize) -> Result<(), Error> {
        let in_range = self
            .springs
            .iter()
            .all(|s| s.nodes.iter().all(|&n| n < nodes))
            && self
                .strains
                .iter()
                .all(|s| s.nodes.iter().all(|&n| n < nodes))
            && self.pins.iter().all(|p| p.node < nodes);

        if !in_range {
            return Err(Error::InvalidStructure);
        }

        let positive = |w: S| w.is_finite() && w > S::ZERO;
        let weights = self.springs.iter().all(|s| positive(s.weight))
            && self.strains.iter().all(|s| positive(s.weight))
            && self.pins.iter().all(|p| positive(p.weight));

        if !weights {
            return Err(Error::Core(tempering_core::Error::InvalidParameter));
        }

        Ok(())
    }

    /// The elastic energy `sum w_i / 2 |A_i x - P_i(A_i x)|^2` at `positions`, in joules.
    #[must_use]
    pub fn energy(&self, positions: &[Vec3<S>]) -> S {
        let half = S::from_f64(0.5);
        let springs = self.springs.iter().fold(S::ZERO, |sum, spring| {
            let edge = sub(positions[spring.nodes[1]], positions[spring.nodes[0]]);
            let gap = sub(edge, spring.project(edge));

            sum + half * spring.weight * dot(gap, gap)
        });
        let strains = self.strains.iter().fold(S::ZERO, |sum, strain| {
            let f = strain.deformation(positions);
            let gap = tensor::add_scaled(&f, -S::ONE, &Strain::project(&f));

            sum + half * strain.weight * tensor::double_dot(&gap, &gap)
        });
        let pins = self.pins.iter().fold(S::ZERO, |sum, pin| {
            let gap = sub(positions[pin.node], pin.target);

            sum + half * pin.weight * dot(gap, gap)
        });

        springs + strains + pins
    }

    /// Adds `sum w_i A_i^T (A_i x - P_i(A_i x))`, the gradient of
    /// [`energy`](Self::energy), to `out`.
    pub(crate) fn add_gradient(&self, positions: &[Vec3<S>], out: &mut [Vec3<S>]) {
        for spring in self.springs {
            let [a, b] = spring.nodes;
            let edge = sub(positions[b], positions[a]);
            let force = scale(sub(edge, spring.project(edge)), spring.weight);

            out[b] = add(out[b], force);
            out[a] = sub(out[a], force);
        }

        for strain in self.strains {
            let f = strain.deformation(positions);
            let gap = tensor::add_scaled(&f, -S::ONE, &Strain::project(&f));

            scatter_strain(strain, &gap, out);
        }

        for pin in self.pins {
            let force = scale(sub(positions[pin.node], pin.target), pin.weight);
            out[pin.node] = add(out[pin.node], force);
        }
    }

    /// Adds `sum w_i A_i^T P_i(A_i x)`, the constraint part of the right-hand side of the
    /// global step, to `out`.
    pub(crate) fn add_projections(&self, positions: &[Vec3<S>], out: &mut [Vec3<S>]) {
        for spring in self.springs {
            let [a, b] = spring.nodes;
            let edge = sub(positions[b], positions[a]);
            let target = scale(spring.project(edge), spring.weight);

            out[b] = add(out[b], target);
            out[a] = sub(out[a], target);
        }

        for strain in self.strains {
            let rotation = Strain::project(&strain.deformation(positions));

            scatter_strain(strain, &rotation, out);
        }

        for pin in self.pins {
            out[pin.node] = add(out[pin.node], scale(pin.target, pin.weight));
        }
    }
}

/// Adds `w A^T m` for a strain constraint and a 3 x 3 tensor `m` to `out`: node `a` gets
/// `w * sum_j c_a[j] m[i][j]` in coordinate `i`.
fn scatter_strain<S: Scalar>(strain: &Strain<S>, m: &Mat3<S>, out: &mut [Vec3<S>]) {
    for (&node, c) in strain.nodes.iter().zip(&strain.coefficients) {
        let contribution: Vec3<S> = core::array::from_fn(|i| {
            strain.weight * (c[0] * m[i][0] + c[1] * m[i][1] + c[2] * m[i][2])
        });

        out[node] = add(out[node], contribution);
    }
}

/// Returns `a + b`.
pub(crate) fn add<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Returns `a - b`.
pub(crate) fn sub<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Returns `factor * a`.
pub(crate) fn scale<S: Scalar>(a: Vec3<S>, factor: S) -> Vec3<S> {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

/// Returns `a . b`.
pub(crate) fn dot<S: Scalar>(a: Vec3<S>, b: Vec3<S>) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
