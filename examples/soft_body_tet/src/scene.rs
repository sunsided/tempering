//! The cantilever: mesh, material, masses, weight and clamp.

use alloc::vec;
use alloc::vec::Vec;

use femto::Error;
use femto::boundary::DofMask;
use femto::dynamics::material::{Corotational, Hyperelastic, StableNeoHookean};
use femto::dynamics::tensor::Mat3;
use femto::dynamics::{
    ElasticBody, Newton, NewtonConfig, StaticProblem, gravity_load, lumped_mass,
};
use femto::material::LinearIsotropic;
use femto::mesh::MeshView;
use tempering_core::{Budget, StopReason};

use crate::mesh::Block;

/// Length of the bar in meters.
pub const LENGTH: f64 = 2.0;

/// Side of the square cross-section in meters.
pub const SIDE: f64 = 0.5;

/// Young's modulus in pascals: about as soft as a foam block.
pub const YOUNG: f64 = 1.0e5;

/// Poisson's ratio.
pub const POISSON: f64 = 0.4;

/// Density in kilograms per cubic meter.
pub const DENSITY: f64 = 100.0;

/// Gravitational acceleration in meters per second squared, along `-y`.
pub const GRAVITY: [f64; 3] = [0.0, -9.81, 0.0];

/// Residual force, in newtons, at which the Newton solves of this example stop.
pub const FORCE_TOLERANCE: f64 = 1e-6;

/// The material model of the bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Model {
    /// Linear elasticity in the rotated frame of each cell. Cheap; rejects inverted cells.
    Corotational(Corotational<f64>),
    /// Stable Neo-Hookean (Smith, de Goes and Kim 2018). Survives inverted cells.
    StableNeoHookean(StableNeoHookean<f64>),
}

impl Model {
    /// The corotational model with the stiffness of this example.
    ///
    /// # Panics
    ///
    /// Never: the material constants of this example are valid.
    #[must_use]
    pub fn corotational() -> Self {
        Self::Corotational(Corotational::new(&linear()))
    }

    /// The Stable Neo-Hookean model with the stiffness of this example.
    ///
    /// # Panics
    ///
    /// Never: the material constants of this example are valid.
    #[must_use]
    pub fn stable_neo_hookean() -> Self {
        let material = StableNeoHookean::new(&linear())
            .expect("the material constants of this example are valid");

        Self::StableNeoHookean(material)
    }

    /// A short lowercase name for tables and CSV output.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Corotational(_) => "corotational",
            Self::StableNeoHookean(_) => "stable-neo-hookean",
        }
    }
}

/// The linear material both models are derived from.
fn linear() -> LinearIsotropic<f64> {
    LinearIsotropic::from_young_poisson(YOUNG, POISSON)
        .expect("the material constants of this example are valid")
}

impl Hyperelastic<f64> for Model {
    fn energy_density(&self, f: &Mat3<f64>) -> Result<f64, Error> {
        match self {
            Self::Corotational(material) => material.energy_density(f),
            Self::StableNeoHookean(material) => material.energy_density(f),
        }
    }

    fn first_piola(&self, f: &Mat3<f64>) -> Result<Mat3<f64>, Error> {
        match self {
            Self::Corotational(material) => material.first_piola(f),
            Self::StableNeoHookean(material) => material.first_piola(f),
        }
    }

    fn first_piola_differential(&self, f: &Mat3<f64>, df: &Mat3<f64>) -> Result<Mat3<f64>, Error> {
        match self {
            Self::Corotational(material) => material.first_piola_differential(f, df),
            Self::StableNeoHookean(material) => material.first_piola_differential(f, df),
        }
    }
}

/// A bar clamped at `x = 0` under its own weight.
#[derive(Debug, Clone, PartialEq)]
pub struct Cantilever {
    /// The rest mesh.
    pub block: Block,
    /// The material model.
    pub model: Model,
    /// Lumped mass of every degree of freedom, in kilograms.
    pub mass: Vec<f64>,
    /// Weight of every degree of freedom, in newtons.
    pub load: Vec<f64>,
    /// `true` for the degrees of freedom of the clamped nodes.
    pub clamped: Vec<bool>,
}

impl Cantilever {
    /// Builds the bar with `refinement` grid cubes through its thickness, four times as
    /// many along its length.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DegenerateElement`] or [`Error::InvalidStructure`] if `refinement`
    /// is zero.
    pub fn new(refinement: usize, model: Model) -> Result<Self, Error> {
        if refinement == 0 {
            return Err(Error::InvalidStructure);
        }

        let cubes = [4 * refinement, refinement, refinement];
        let edge =
            LENGTH / f64::from(u32::try_from(cubes[0]).map_err(|_| Error::InvalidStructure)?);
        let block = Block::new(cubes, edge);
        let dim = block.nodes.len() * 3;
        let mut mass = vec![0.0; dim];
        let mut load = vec![0.0; dim];
        lumped_mass(
            &MeshView::new(&block.nodes, &block.cells)?,
            DENSITY,
            &mut mass,
        )?;
        gravity_load(&mass, GRAVITY, &mut load)?;
        let clamped = (0..dim).map(|dof| block.column(dof / 3) == 0).collect();

        Ok(Self {
            block,
            model,
            mass,
            load,
            clamped,
        })
    }

    /// The elastic body of the bar.
    ///
    /// # Panics
    ///
    /// Never: the mesh was validated when the bar was built.
    #[must_use]
    pub fn body(&self) -> ElasticBody<'_, f64, u32, Model> {
        let mesh = MeshView::new(&self.block.nodes, &self.block.cells)
            .expect("the mesh was validated when the bar was built");

        ElasticBody::new(mesh, self.model)
    }

    /// Number of degrees of freedom: three per node.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.mass.len()
    }

    /// The node positions of the undeformed bar as a degree-of-freedom vector.
    #[must_use]
    pub fn rest_positions(&self) -> Vec<f64> {
        self.block.nodes.iter().flatten().copied().collect()
    }

    /// Returns how far the free end has dropped: the mean of `rest y - y` over the nodes
    /// of the end face, in meters.
    #[must_use]
    pub fn tip_deflection(&self, positions: &[f64]) -> f64 {
        let (mut sum, mut count) = (0.0, 0.0);

        for (node, rest) in self.block.nodes.iter().enumerate() {
            if self.block.column(node) == self.block.cubes[0] {
                sum += rest[1] - positions[node * 3 + 1];
                count += 1.0;
            }
        }

        sum / count
    }

    /// Solves for the shape in which the bar hangs at rest.
    ///
    /// # Errors
    ///
    /// Returns any error of [`Newton::advance`], and [`Error::LineSearchFailed`] if the
    /// solve stops at its iteration limit before it converges.
    pub fn equilibrium(&self) -> Result<Vec<f64>, Error> {
        let problem = StaticProblem::new(self.body(), &self.load)?;
        let mut positions = self.rest_positions();
        let mut workspace = vec![0.0; Newton::<f64>::workspace_len(&problem)];
        let mut newton = Newton::new(NewtonConfig::new(FORCE_TOLERANCE))?;
        let progress = newton.advance(
            &problem,
            DofMask::new(&self.clamped),
            &mut positions,
            &mut workspace,
            &mut Budget::WorkUnits(u64::MAX),
        )?;

        if progress.stop == StopReason::Converged {
            Ok(positions)
        } else {
            Err(Error::LineSearchFailed)
        }
    }
}
