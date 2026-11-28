//! Drawing the structure and the FEM result with gizmos.

use bevy::prelude::*;
use bridge_session::{Drawing, Joint, Line, Run};
use tempering_bevy::Solver;

use crate::{Bridge, Demo};

/// Pixels per meter of the drawings.
const SCALE: f32 = 58.0;

/// Center of the bridge span in meters (the span runs from 0 to 12 m) and of its height.
const WORLD_CENTER: Vec2 = Vec2::new(6.0, 1.8);

/// Screen position of the structure panel's center.
const STRUCTURE_AT: Vec2 = Vec2::new(-230.0, 190.0);

/// Screen position of the FEM panel's center.
const STRESS_AT: Vec2 = Vec2::new(-230.0, -230.0);

/// Factor applied to the joint displacements for the deformed shape.
const EXAGGERATION: f32 = 40.0;

/// Distance between the parallel strokes of a thick member, in pixels.
const STROKE_GAP: f32 = 1.6;

/// Color of steel members.
const STEEL: Color = Color::srgb(0.62, 0.70, 0.81);

/// Color of aluminium members.
const ALUMINIUM: Color = Color::srgb(0.36, 0.42, 0.47);

/// Color of members in tension.
const TENSION: Color = Color::srgb(0.42, 0.63, 1.0);

/// Color of members in compression.
const COMPRESSION: Color = Color::srgb(1.0, 0.48, 0.40);

/// Color of the deformed shape.
const DEFORMED: Color = Color::srgb(0.49, 0.53, 0.58);

/// Color of joints, supports and loads.
const MARKS: Color = Color::srgb(0.88, 0.65, 0.27);

/// Draws both panels for the current or the best design.
#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy hands system parameters over by value"
)]
pub fn panels(runs: Query<&Solver<Run>, With<Bridge>>, demo: Res<Demo>, mut gizmos: Gizmos) {
    for solver in &runs {
        let drawing = if demo.show_best {
            solver.0.best()
        } else {
            solver.0.current()
        };

        structure(&mut gizmos, &drawing);
        stress(&mut gizmos, &drawing);
    }
}

/// Draws the members by material and section, with supports and loads.
fn structure(gizmos: &mut Gizmos, drawing: &Drawing) {
    for line in &drawing.lines {
        let color = if line.steel { STEEL } else { ALUMINIUM };
        member(gizmos, STRUCTURE_AT, line.ends, strokes(line), color);
    }

    marks(gizmos, STRUCTURE_AT, &drawing.joints);
}

/// Draws the deformed shape and the members colored by stress.
fn stress(gizmos: &mut Gizmos, drawing: &Drawing) {
    for line in &drawing.lines {
        gizmos.line_2d(
            to_screen(STRESS_AT, displaced(line, 0)),
            to_screen(STRESS_AT, displaced(line, 1)),
            DEFORMED,
        );
    }

    for line in &drawing.lines {
        member(
            gizmos,
            STRESS_AT,
            line.ends,
            strokes(line),
            stress_color(line),
        );
    }

    marks(gizmos, STRESS_AT, &drawing.joints);
}

/// Draws one member as `count` parallel strokes.
fn member(gizmos: &mut Gizmos, at: Vec2, ends: [[f64; 2]; 2], count: u8, color: Color) {
    let from = to_screen(at, ends[0]);
    let to = to_screen(at, ends[1]);
    let normal = (to - from).perp().normalize_or_zero();

    for stroke in 0..count {
        let offset = normal * STROKE_GAP * (f32::from(stroke) - f32::from(count - 1) / 2.0);
        gizmos.line_2d(from + offset, to + offset, color);
    }
}

/// Returns the number of strokes of a member: one, two or three for 10, 20 and 40 cm².
fn strokes(line: &Line) -> u8 {
    if line.area > 30.0e-4 {
        3
    } else if line.area > 15.0e-4 {
        2
    } else {
        1
    }
}

/// Returns the stress color of a member, more opaque the more it is utilized.
fn stress_color(line: &Line) -> Color {
    let base = if line.stress > 0.0 {
        TENSION
    } else {
        COMPRESSION
    };

    base.with_alpha(0.15 + 0.85 * to_f32(line.utilization.min(1.0)))
}

/// Draws joints, the two supports and the deck loads.
fn marks(gizmos: &mut Gizmos, at: Vec2, joints: &[Joint]) {
    for joint in joints.iter().filter(|joint| joint.connected) {
        let position = to_screen(at, joint.position);
        gizmos.circle_2d(position, 2.5, MARKS);

        if joint.pin || joint.roller {
            support(gizmos, position, joint.roller);
        }

        if joint.load > 0.0 {
            gizmos
                .arrow_2d(position + Vec2::Y * 30.0, position + Vec2::Y * 4.0, MARKS)
                .with_tip_length(8.0);
        }
    }
}

/// Draws a support triangle below `position`, with wheels for a roller.
fn support(gizmos: &mut Gizmos, position: Vec2, roller: bool) {
    let top = position - Vec2::Y * 3.0;
    let left = top + Vec2::new(-10.0, -14.0);
    let right = top + Vec2::new(10.0, -14.0);
    gizmos.linestrip_2d([top, left, right, top], MARKS);

    if roller {
        for dx in [-6.0, 0.0, 6.0] {
            gizmos.circle_2d(left + Vec2::new(10.0 + dx, -4.0), 3.0, MARKS);
        }
    }
}

/// Returns end `end` of a member moved by the exaggerated displacement, in meters.
fn displaced(line: &Line, end: usize) -> [f64; 2] {
    let [x, y] = line.ends[end];
    let [dx, dy] = line.displacements[end];
    let factor = f64::from(EXAGGERATION);

    [x + factor * dx, y + factor * dy]
}

/// Converts a position in meters to screen coordinates of the panel centered at `at`.
fn to_screen(at: Vec2, meters: [f64; 2]) -> Vec2 {
    let world = Vec2::new(to_f32(meters[0]), to_f32(meters[1]));

    at + (world - WORLD_CENTER) * SCALE
}

/// Converts a length or ratio to `f32` for drawing.
fn to_f32(value: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "drawing coordinates do not need double precision"
    )]
    let narrowed = value as f32;

    narrowed
}
