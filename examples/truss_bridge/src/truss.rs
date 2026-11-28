//! The pin-jointed truss as a matrix-free stiffness operator for `femto`.
//!
//! `femto` ships triangle and tetrahedron elements. A bar that only carries axial force is
//! not among them, and it does not need to be: a solver of `femto::solve` works against the
//! [`LinearOperator`] and [`Diagonal`] contracts, and this module implements them for a
//! truss in forty lines.

use femto::operator::LinearOperator;
use femto::solve::Diagonal;
use femto::{Error, Scalar, ensure_len};

use crate::design::Design;
use crate::layout::{DOFS, MEMBER_NODES, MEMBERS, NODES};

/// Fraction of the lightest profile's rigidity that an absent member keeps.
///
/// With a little stiffness left in every candidate member, the stiffness matrix of any
/// design is positive definite and the solve always has an answer. A design that would be
/// a mechanism without it shows up as a structure about ten thousand times too soft, which
/// the compliance term of the objective prices accordingly. The same device is known as the
/// minimum stiffness in density-based topology optimization.
pub const ABSENT_STIFFNESS_RATIO: f64 = 1.0e-4;

/// One candidate member, reduced to what the stiffness operator needs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Bar {
    /// The two joints the bar connects.
    pub ends: [usize; 2],
    /// Unit vector from the first to the second joint.
    pub direction: [f64; 2],
    /// Length in meters.
    pub length: f64,
    /// Axial stiffness `E A / L` in newtons per meter. Positive for absent members too, see
    /// [`ABSENT_STIFFNESS_RATIO`].
    pub stiffness: f64,
}

impl Bar {
    /// Describes member `member` of `design`.
    ///
    /// # Panics
    ///
    /// Panics if `member` is not below [`MEMBERS`].
    #[must_use]
    pub fn of(design: &Design, member: usize) -> Self {
        Self::at(design, &design.positions(), member)
    }

    /// Describes member `member` with the section `design` gives it and its joints at
    /// `positions` instead of where `design` puts them.
    ///
    /// This is how a refinement of the joint positions sees the truss: topology and
    /// sections from the design, geometry from a continuous parameter vector.
    ///
    /// # Panics
    ///
    /// Panics if `member` is not below [`MEMBERS`].
    #[must_use]
    pub fn at(design: &Design, positions: &[[f64; 2]; NODES], member: usize) -> Self {
        let ends = MEMBER_NODES[member];
        let [from, to] = ends.map(|node| positions[node]);
        let [dx, dy] = [to[0] - from[0], to[1] - from[1]];
        let length = Scalar::sqrt(dx * dx + dy * dy);
        let rigidity = design.section(member).profile().map_or(
            ABSENT_STIFFNESS_RATIO * crate::catalog::CATALOG[0].rigidity(),
            crate::catalog::Profile::rigidity,
        );

        Self {
            ends,
            direction: [dx / length, dy / length],
            length,
            stiffness: rigidity / length,
        }
    }

    /// Returns the axial rigidity `E A` of the bar in newtons.
    #[must_use]
    pub fn rigidity(&self) -> f64 {
        self.stiffness * self.length
    }

    /// Returns how much longer the bar gets under the joint displacements `u`, in meters.
    ///
    /// Negative for a bar that is compressed. `u` holds [`DOFS`] entries.
    #[must_use]
    pub fn elongation(&self, u: &[f64]) -> f64 {
        let [a, b] = self.ends;
        let [cos, sin] = self.direction;

        (u[2 * b] - u[2 * a]) * cos + (u[2 * b + 1] - u[2 * a + 1]) * sin
    }

    /// Returns the axial strain under the joint displacements `u`: elongation per length.
    #[must_use]
    pub fn strain(&self, u: &[f64]) -> f64 {
        self.elongation(u) / self.length
    }
}

/// Describes every candidate member of `design`, indexed like
/// [`MEMBER_NODES`].
#[must_use]
pub fn bars(design: &Design) -> [Bar; MEMBERS] {
    bars_at(design, &design.positions())
}

/// Describes every candidate member of `design` with its joints at `positions`, see
/// [`Bar::at`].
#[must_use]
pub fn bars_at(design: &Design, positions: &[[f64; 2]; NODES]) -> [Bar; MEMBERS] {
    core::array::from_fn(|member| Bar::at(design, positions, member))
}

/// The stiffness matrix of a truss, applied bar by bar without ever being assembled.
///
/// Maps joint displacements to the joint forces that hold them. Without supports the
/// operator is only positive *semi*-definite; wrap it in
/// [`Constrained`](femto::operator::Constrained) with the support mask before solving.
#[derive(Debug, Clone, Copy)]
pub struct Stiffness<'a> {
    /// The bars of the truss.
    bars: &'a [Bar; MEMBERS],
}

impl<'a> Stiffness<'a> {
    /// Creates the operator over `bars`.
    #[must_use]
    pub const fn new(bars: &'a [Bar; MEMBERS]) -> Self {
        Self { bars }
    }
}

impl LinearOperator<f64> for Stiffness<'_> {
    fn dim(&self) -> usize {
        DOFS
    }

    fn apply(&self, x: &[f64], out: &mut [f64], _scratch: &mut [f64]) -> Result<(), Error> {
        ensure_len(DOFS, x.len())?;
        ensure_len(DOFS, out.len())?;
        out.fill(0.0);

        for bar in self.bars {
            let force = bar.stiffness * bar.elongation(x);
            let [a, b] = bar.ends;
            let [cos, sin] = bar.direction;

            out[2 * a] -= force * cos;
            out[2 * a + 1] -= force * sin;
            out[2 * b] += force * cos;
            out[2 * b + 1] += force * sin;
        }

        Ok(())
    }
}

impl Diagonal<f64> for Stiffness<'_> {
    fn diagonal(&self, out: &mut [f64]) -> Result<(), Error> {
        ensure_len(DOFS, out.len())?;
        out.fill(0.0);

        for bar in self.bars {
            let [cos, sin] = bar.direction;

            for end in bar.ends {
                out[2 * end] += bar.stiffness * cos * cos;
                out[2 * end + 1] += bar.stiffness * sin * sin;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Section;

    /// Applies the stiffness of `design` to `x`.
    fn apply(design: &Design, x: &[f64; DOFS]) -> [f64; DOFS] {
        let bars = bars(design);
        let mut out = [0.0; DOFS];
        Stiffness::new(&bars).apply(x, &mut out, &mut []).unwrap();

        out
    }

    /// A displacement field without any symmetry, for probing the operator.
    fn probe(seed: f64) -> [f64; DOFS] {
        let mut value = seed;

        core::array::from_fn(|_| {
            value = (value * 37.0 + 11.0) % 101.0;
            value / 101.0 - 0.5
        })
    }

    /// Translating or rotating the whole truss produces no forces.
    #[test]
    fn rigid_motions_cost_no_force() {
        let design = Design::ground_structure();
        let translation: [f64; DOFS] =
            core::array::from_fn(|dof| if dof % 2 == 0 { 0.3 } else { -0.7 });
        let rotation: [f64; DOFS] = core::array::from_fn(|dof| {
            let [x, y] = design.position(dof / 2);

            if dof % 2 == 0 { -y } else { x }
        });

        for field in [translation, rotation] {
            for force in apply(&design, &field) {
                assert!(force.abs() < 1e-3, "force {force} on a rigid motion");
            }
        }
    }

    /// The stiffness operator is symmetric: `x · K y = y · K x`.
    #[test]
    fn operator_is_symmetric() {
        let design = Design::ground_structure();
        let (x, y) = (probe(1.0), probe(2.0));
        let dot =
            |a: &[f64; DOFS], b: &[f64; DOFS]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };

        let xky = dot(&x, &apply(&design, &y));
        let ykx = dot(&y, &apply(&design, &x));

        assert!((xky - ykx).abs() <= 1e-12 * xky.abs());
    }

    /// The diagonal agrees with the operator applied to unit vectors.
    #[test]
    fn diagonal_matches_unit_vector_products() {
        let design = Design::ground_structure();
        let bars = bars(&design);
        let mut diagonal = [0.0; DOFS];
        Stiffness::new(&bars).diagonal(&mut diagonal).unwrap();

        for dof in 0..DOFS {
            let unit: [f64; DOFS] = core::array::from_fn(|i| if i == dof { 1.0 } else { 0.0 });
            let column = apply(&design, &unit);

            assert!((column[dof] - diagonal[dof]).abs() <= 1e-9 * diagonal[dof]);
        }
    }

    /// A design without members still has a positive, tiny diagonal.
    #[test]
    fn absent_members_keep_a_trace_of_stiffness() {
        let design = Design::uniform(Section::ABSENT);
        let mut diagonal = [0.0; DOFS];
        Stiffness::new(&bars(&design))
            .diagonal(&mut diagonal)
            .unwrap();

        assert_eq!(diagonal.len(), 2 * NODES);
        assert!(diagonal.iter().all(|&entry| entry > 0.0 && entry < 1.0e5));
    }

    /// Vectors of the wrong length are reported instead of panicking.
    #[test]
    fn wrong_lengths_are_reported() {
        let bars = bars(&Design::ground_structure());
        let mut short = [0.0; 3];

        assert!(
            Stiffness::new(&bars)
                .apply(&[0.0; DOFS], &mut short, &mut [])
                .is_err()
        );
        assert!(Stiffness::new(&bars).diagonal(&mut short).is_err());
    }
}
