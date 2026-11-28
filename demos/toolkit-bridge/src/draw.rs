//! Drawing: the bridge with its bars coloured by stress, the vehicle, and the gusset plate
//! of the selected joint as a von Mises field with the bars that load it.
//!
//! The window has a fixed layout: the bridge on the left, the plate on the right, the
//! figures below the bridge. Positions in meters become pixels through [`Layout`].

use game_toolkit::prelude::*;
use toolkit_bridge::gusset::PLATE;
use toolkit_bridge::traffic::{VEHICLE_LOAD, span};
use toolkit_bridge::{Gusset, PlateStress, Traffic};
use truss_bridge::design::grid_position;
use truss_bridge::layout::{COLUMNS, NODES, PIN, ROLLER, SPACING, node};
use truss_bridge::view::Member;

/// Background colour.
const BACKGROUND: [f32; 4] = [0.07, 0.08, 0.1, 1.0];

/// Colour of text, joints and outlines.
const INK: [f32; 4] = [0.85, 0.87, 0.9, 1.0];

/// Colour of secondary text and the undeformed bridge.
const FAINT: [f32; 4] = [0.4, 0.43, 0.47, 1.0];

/// Colour of the selected joint and the vehicle.
const HIGHLIGHT: [f32; 4] = [1.0, 0.85, 0.3, 1.0];

/// Colour of a bar in tension at its allowable stress.
const TENSION: [f32; 3] = [0.95, 0.3, 0.25];

/// Colour of a bar in compression at its allowable stress.
const COMPRESSION: [f32; 3] = [0.3, 0.55, 1.0];

/// Colour of an idle bar.
const IDLE: [f32; 3] = [0.55, 0.57, 0.6];

/// Stops of the plate's von Mises colour map, zero to [`PLATE_RANGE`].
const PLATE_STOPS: [[f32; 3]; 4] = [
    [0.12, 0.14, 0.3],
    [0.2, 0.55, 0.6],
    [0.95, 0.8, 0.3],
    [0.85, 0.2, 0.15],
];

/// Von Mises stress at the top of the plate's colour map, in pascals.
const PLATE_RANGE: f64 = 120.0e6;

/// Exaggeration of the drawn displacements.
const DEFORMATION: f64 = 30.0;

/// Pixels per meter of the bridge.
const BRIDGE_SCALE: f32 = 65.0;

/// Screen position of the left support, in pixels.
const BRIDGE_ORIGIN: [f32; 2] = [80.0, 440.0];

/// Top-left corner of the plate panel, in pixels.
const PLATE_ORIGIN: [f32; 2] = [980.0, 190.0];

/// Edge length of the drawn plate, in pixels.
const PLATE_SIZE: f32 = 300.0;

/// Length of the bar stubs drawn at the plate's edge, in pixels.
const STUB: f32 = 45.0;

/// How close to a joint a click must land to select it, in pixels.
const PICK_RADIUS: f32 = 16.0;

/// Maps the bridge's meters to the window's pixels, and back for the mouse.
#[derive(Debug, Clone, Copy)]
pub struct Layout {
    /// Screen position of the left support.
    origin: [f32; 2],
    /// Pixels per meter.
    scale: f32,
}

impl Layout {
    /// The fixed layout of the window.
    pub const fn new() -> Self {
        Self {
            origin: BRIDGE_ORIGIN,
            scale: BRIDGE_SCALE,
        }
    }

    /// Returns the screen position of a point of the bridge, `y` up in meters.
    fn to_screen(self, [x, y]: [f64; 2]) -> [f32; 2] {
        [
            self.origin[0] + narrow(x) * self.scale,
            self.origin[1] - narrow(y) * self.scale,
        ]
    }

    /// Returns the joint within [`PICK_RADIUS`] of the screen point `at`, if any.
    pub fn joint_at(self, at: [f32; 2]) -> Option<usize> {
        (0..NODES).find(|&joint| {
            let [x, y] = self.to_screen(grid_position(joint));

            (x - at[0]).hypot(y - at[1]) <= PICK_RADIUS
        })
    }

    /// Returns the deck position under the screen point `at`, if `at` is over the bridge.
    pub fn deck_position_at(self, at: [f32; 2]) -> Option<f64> {
        let [left, deck] = self.to_screen([0.0, 0.0]);
        let [right, top] = self.to_screen([span(), 2.0 * SPACING]);
        let over = (left - 40.0..=right + 40.0).contains(&at[0])
            && (top - 40.0..=deck + 60.0).contains(&at[1]);

        over.then(|| f64::from((at[0] - left) / self.scale).clamp(0.0, span()))
    }
}

/// Draws the whole frame.
pub fn scene(
    painter: &mut Painter<'_>,
    layout: &Layout,
    traffic: &Traffic,
    gusset: &Gusset,
    plate: &PlateStress,
    joint: usize,
) {
    painter.clear(BACKGROUND);
    painter.text([80.0, 40.0], "Pratt truss, St 20 steel bars", 22.0, INK);
    painter.text(
        [80.0, 72.0],
        "bar colour: axial stress / allowable 160 MPa;  deformation x30",
        16.0,
        FAINT,
    );

    bridge(painter, *layout, traffic, joint);
    vehicle(painter, *layout, traffic);
    stress_legend(painter, [80.0, 520.0]);
    figures(painter, [80.0, 590.0], traffic, plate);
    gusset_panel(painter, traffic, gusset, plate, joint);
}

/// Draws the undeformed bridge faintly, the deformed one coloured by stress, the joints
/// and the supports.
fn bridge(painter: &mut Painter<'_>, layout: Layout, traffic: &Traffic, joint: usize) {
    let response = traffic.response();

    for member in traffic.members() {
        painter.line(
            layout.to_screen(member.from),
            layout.to_screen(member.to),
            1.0,
            FAINT,
        );
    }

    for member in traffic.members() {
        let [from, to] = member.displaced(response, DEFORMATION);

        painter.line(
            layout.to_screen(from),
            layout.to_screen(to),
            6.0,
            bar_colour(&member),
        );
    }

    for node in 0..NODES {
        let [ux, uy] = response.displacement_of(node);
        let [x, y] = grid_position(node);
        let at = layout.to_screen([x + DEFORMATION * ux, y + DEFORMATION * uy]);

        painter.circle(at, 4.5, INK);

        if node == joint {
            painter.circle_outline(at, 12.0, 2.5, HIGHLIGHT);
        }
    }

    for support in [PIN, ROLLER] {
        let [x, y] = layout.to_screen(grid_position(support));
        painter.polygon(
            &[[x, y + 6.0], [x - 14.0, y + 28.0], [x + 14.0, y + 28.0]],
            FAINT,
            0_i16,
        );
    }
}

/// Draws the vehicle where it stands on the deformed deck, with its weight.
fn vehicle(painter: &mut Painter<'_>, layout: Layout, traffic: &Traffic) {
    let [x, y] = layout.to_screen(deformed_deck(traffic));

    painter.rect([x - 40.0, y - 90.0], [80.0, 34.0], HIGHLIGHT);
    painter.line([x, y - 56.0], [x, y - 14.0], 3.0, HIGHLIGHT);
    painter.polygon(
        &[[x, y - 6.0], [x - 8.0, y - 18.0], [x + 8.0, y - 18.0]],
        HIGHLIGHT,
        0_i16,
    );
    painter.text(
        [x - 28.0, y - 86.0],
        &format!("{:.0} kN", VEHICLE_LOAD / 1e3),
        18.0,
        BACKGROUND,
    );
}

/// Returns the point of the deformed deck under the vehicle, in meters: the displacements
/// of the two deck joints around it, interpolated and exaggerated like the bars.
fn deformed_deck(traffic: &Traffic) -> [f64; 2] {
    let position = traffic.vehicle();
    let left = (0..COLUMNS - 1)
        .rev()
        .find(|&column| grid_position(node(column, 0))[0] <= position)
        .unwrap_or(0);
    let share = (position - grid_position(node(left, 0))[0]) / SPACING;
    let response = traffic.response();
    let [a, b] = [left, left + 1].map(|column| response.displacement_of(node(column, 0)));
    let blend = |axis: usize| DEFORMATION * (a[axis] + share * (b[axis] - a[axis]));

    [position + blend(0), blend(1)]
}

/// Draws the bar colour scale from full compression to full tension at `top_left`.
fn stress_legend(painter: &mut Painter<'_>, [left, top]: [f32; 2]) {
    let width = 360.0;
    let bands = 36_u8;

    for band in 0..bands {
        let fraction = f32::from(band) / f32::from(bands - 1);
        let utilization = f64::from(2.0 * fraction - 1.0);
        let colour = stress_colour(utilization.abs(), utilization > 0.0);
        let band_width = width / f32::from(bands);

        painter.rect(
            [left + band_width * f32::from(band), top],
            [band_width + 0.5, 14.0],
            colour,
        );
    }

    painter.text([left, top + 20.0], "-160 MPa  compression", 14.0, FAINT);
    painter.text([left + width / 2.0 - 4.0, top + 20.0], "0", 14.0, FAINT);
    painter.text(
        [left + width - 130.0, top + 20.0],
        "tension  +160 MPa",
        14.0,
        FAINT,
    );
}

/// Writes the figures of the truss and the plate, and the key bindings.
fn figures(
    painter: &mut Painter<'_>,
    [left, top]: [f32; 2],
    traffic: &Traffic,
    plate: &PlateStress,
) {
    let stresses: Vec<f64> = traffic.members().map(|m| m.stress).collect();
    let tension = stresses.iter().copied().fold(0.0, f64::max);
    let compression = stresses.iter().copied().fold(0.0, f64::min);
    let peak = plate.von_mises.iter().copied().fold(0.0, f64::max);
    let lines = [
        format!(
            "vehicle at {:.1} m   bars: tension up to {:.0} MPa, compression down to {:.0} MPa",
            traffic.vehicle(),
            tension / 1e6,
            compression / 1e6,
        ),
        format!(
            "gusset plate: peak von Mises {:.0} MPa   CG iterations: truss {}, plate {}",
            peak / 1e6,
            traffic.response().iterations,
            plate.iterations,
        ),
        "drag on the bridge: move vehicle   click a joint / Tab: select   Space: pause".to_owned(),
    ];

    for (row, line) in (0_u8..).zip(&lines) {
        let colour = if row == 2 { FAINT } else { INK };

        painter.text([left, top + 26.0 * f32::from(row)], line, 17.0, colour);
    }
}

/// Draws the plate of `joint`: the von Mises field, the bars bolted to it with their
/// forces, and the external force at the pin.
fn gusset_panel(
    painter: &mut Painter<'_>,
    traffic: &Traffic,
    gusset: &Gusset,
    plate: &PlateStress,
    joint: usize,
) {
    let left = PLATE_ORIGIN[0];
    painter.text(
        [left, 40.0],
        &format!("gusset plate of joint {joint}"),
        22.0,
        INK,
    );
    painter.text(
        [left, 72.0],
        "0.8 m of galvanized square steel, 12 mm",
        16.0,
        FAINT,
    );
    painter.text([left, 94.0], "von Mises stress 0..120 MPa", 16.0, FAINT);

    von_mises_field(painter, gusset, plate);

    let loads = traffic.joint_loads(joint);

    for pull in &loads.pulls {
        bar_stub(painter, pull.direction, pull.force);
    }

    external_force(painter, loads.external);
}

/// Draws the plate coloured by von Mises stress, averaged from the cells to the nodes so
/// that the constant-stress triangles blend into a smooth field.
fn von_mises_field(painter: &mut Painter<'_>, gusset: &Gusset, plate: &PlateStress) {
    let mesh = gusset.mesh();
    let mut sums = vec![(0.0, 0.0); mesh.nodes.len()];

    for (cell, &stress) in mesh.cells.iter().zip(&plate.von_mises) {
        for &node in cell {
            let (total, count) = &mut sums[node as usize];
            *total += stress;
            *count += 1.0;
        }
    }

    let vertices: Vec<[f32; 2]> = mesh.nodes.iter().copied().map(plate_to_screen).collect();
    let colours: Vec<[f32; 4]> = sums
        .iter()
        .map(|&(total, count)| plate_colour(total / count))
        .collect();
    let indices: Vec<u32> = mesh.cells.iter().flatten().copied().collect();

    painter.triangles_colored(&vertices, &indices, &colours, 0_i16);
}

/// Draws the stub of a bar leaving the plate along `direction`, with its force in kN.
fn bar_stub(painter: &mut Painter<'_>, direction: [f64; 2], force: f64) {
    let reach = (PLATE / 2.0) / direction[0].abs().max(direction[1].abs());
    let exit = plate_to_screen(direction.map(|d| PLATE / 2.0 + d * reach));
    let [dx, dy] = [narrow(direction[0]), -narrow(direction[1])];
    let end = [exit[0] + dx * STUB, exit[1] + dy * STUB];
    let colour = stress_colour(1.0, force > 0.0);
    let label = [end[0] + dx * 12.0 - 26.0, end[1] + dy * 12.0 - 9.0];

    painter.line(exit, end, 12.0, colour);
    painter.text(label, &format!("{:+.0} kN", force / 1e3), 15.0, INK);
}

/// Draws the external force at the pin as an arrow, if there is one.
fn external_force(painter: &mut Painter<'_>, force: [f64; 2]) {
    let magnitude = force[0].hypot(force[1]);

    if magnitude < 1.0 {
        return;
    }

    let centre = plate_to_screen([PLATE / 2.0; 2]);
    let [dx, dy] = [narrow(force[0] / magnitude), -narrow(force[1] / magnitude)];
    let tip = [centre[0] + dx * 60.0, centre[1] + dy * 60.0];

    painter.line(centre, tip, 3.0, HIGHLIGHT);
    painter.circle(tip, 5.0, HIGHLIGHT);
    painter.text(
        [tip[0] + 8.0, tip[1] - 8.0],
        &format!("{:.0} kN", magnitude / 1e3),
        15.0,
        HIGHLIGHT,
    );
}

/// Returns the screen position of a point of the plate, `[0, 0]` its bottom-left corner.
fn plate_to_screen([x, y]: [f64; 2]) -> [f32; 2] {
    let scale = PLATE_SIZE / narrow(PLATE);

    [
        PLATE_ORIGIN[0] + narrow(x) * scale,
        PLATE_ORIGIN[1] + PLATE_SIZE - narrow(y) * scale,
    ]
}

/// Returns the colour of a bar from its utilization and sign.
fn bar_colour(member: &Member) -> [f32; 4] {
    stress_colour(member.utilization(), member.is_in_tension())
}

/// Mixes the idle colour toward tension or compression by `utilization`, clamped to one.
fn stress_colour(utilization: f64, tension: bool) -> [f32; 4] {
    let target = if tension { TENSION } else { COMPRESSION };
    let weight = narrow(utilization.clamp(0.0, 1.0));
    let mix = |channel: usize| IDLE[channel] + weight * (target[channel] - IDLE[channel]);

    [mix(0), mix(1), mix(2), 1.0]
}

/// Maps a von Mises stress to the plate's colour map, clamped to [`PLATE_RANGE`].
fn plate_colour(stress: f64) -> [f32; 4] {
    let scaled = (stress / PLATE_RANGE).clamp(0.0, 1.0) * 3.0;
    let lower = [1.0, 2.0]
        .iter()
        .take_while(|&&stop| scaled >= stop)
        .count();
    let weight = narrow(scaled - [0.0, 1.0, 2.0][lower]);
    let [a, b] = [PLATE_STOPS[lower], PLATE_STOPS[lower + 1]];
    let mix = |channel: usize| a[channel] + weight * (b[channel] - a[channel]);

    [mix(0), mix(1), mix(2), 1.0]
}

/// Converts a length, ratio or coordinate to `f32` for drawing.
fn narrow(value: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "drawing coordinates do not need double precision"
    )]
    let narrowed = value as f32;

    narrowed
}
