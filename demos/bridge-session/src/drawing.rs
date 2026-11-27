//! [`Drawing`]: a design as lines and joints, with the FEM result on top.

use truss_bridge::Design;
use truss_bridge::analysis::Response;
use truss_bridge::layout::{LOADS, NODES, PIN, ROLLER};
use truss_bridge::view;

/// Young's modulus between aluminium (70 gigapascals) and steel (210 gigapascals), in pascals.
const STEEL_THRESHOLD: f64 = 1.0e11;

/// One present member, ready to draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    /// Index of the member among the candidates of the layout.
    pub index: usize,
    /// Undeformed end positions in meters, x along the span, y upwards.
    pub ends: [[f64; 2]; 2],
    /// Joint displacements of the two ends in meters, unscaled. Add a multiple of them to
    /// [`ends`](Self::ends) to draw an exaggerated deformed shape.
    pub displacements: [[f64; 2]; 2],
    /// Cross-section area in square meters; a natural line width.
    pub area: f64,
    /// Axial stress in pascals, positive in tension.
    pub stress: f64,
    /// Absolute stress over the allowable stress; above one means overstressed.
    pub utilization: f64,
    /// `true` for steel, `false` for aluminium.
    pub steel: bool,
    /// Name of the profile, such as `St 20`.
    pub profile: &'static str,
}

/// One joint of the ground structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Joint {
    /// Position in meters.
    pub position: [f64; 2],
    /// Displacement in meters, unscaled.
    pub displacement: [f64; 2],
    /// Downward deck load in newtons; zero for unloaded joints.
    pub load: f64,
    /// `true` for the pinned support.
    pub pin: bool,
    /// `true` for the roller support.
    pub roller: bool,
    /// `true` if at least one present member ends here.
    pub connected: bool,
}

/// A design with its analysis, ready to draw.
#[derive(Debug, Clone, PartialEq)]
pub struct Drawing {
    /// The present members.
    pub lines: Vec<Line>,
    /// All joints, indexed like the layout.
    pub joints: Vec<Joint>,
    /// Largest joint displacement in meters; zero for a design without load.
    pub peak_displacement: f64,
}

impl Drawing {
    /// Builds the drawing of `design` with the stresses and displacements of `response`.
    #[must_use]
    pub fn of(design: &Design, response: &Response) -> Self {
        let lines: Vec<Line> = view::members(design, response)
            .map(|member| Line {
                index: member.index,
                ends: [member.from, member.to],
                displacements: [
                    response.displacement_of(member.ends[0]),
                    response.displacement_of(member.ends[1]),
                ],
                area: member.profile.area,
                stress: member.stress,
                utilization: member.utilization(),
                steel: member.profile.youngs_modulus > STEEL_THRESHOLD,
                profile: member.profile.name,
            })
            .collect();

        let joints = (0..NODES)
            .map(|node| joint(design, response, &lines, node))
            .collect();

        Self {
            lines,
            joints,
            peak_displacement: response.peak_displacement(),
        }
    }
}

/// Describes joint `node` of `design`.
fn joint(design: &Design, response: &Response, lines: &[Line], node: usize) -> Joint {
    let position = design.position(node);
    let connected = lines.iter().any(|line| line.ends.contains(&position));

    Joint {
        position,
        displacement: response.displacement_of(node),
        load: -LOADS[2 * node + 1],
        pin: node == PIN,
        roller: node == ROLLER,
        connected,
    }
}
