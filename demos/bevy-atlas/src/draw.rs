//! Drawing the current and the best layout with gizmos.

use atlas_session::{ATLAS, Layout, Rect, Run};
use bevy::prelude::*;
use tempering_bevy::Solver;

use crate::Atlas;

/// Edge length of a drawn atlas, in logical pixels.
const PANEL: f32 = 600.0;

/// Horizontal distance of each panel's center from the window center, in logical pixels.
const PANEL_OFFSET: f32 = 330.0;

/// Vertical position of the panels' centers, in logical pixels; below the window center to
/// leave room for the HUD.
const PANEL_Y: f32 = -60.0;

/// Color of a rectangle that neither overlaps nor overflows.
const PLACED: Color = Color::srgb(0.30, 0.78, 0.55);

/// Color of a rectangle that overlaps another one.
const OVERLAPPING: Color = Color::srgb(0.92, 0.33, 0.33);

/// Color of a rectangle that reaches past the atlas edge.
const OVERFLOWING: Color = Color::srgb(0.95, 0.65, 0.25);

/// Color of the atlas frame.
const FRAME: Color = Color::srgb(0.55, 0.58, 0.65);

/// Draws the current layout on the left and the best layout on the right.
pub fn layouts(runs: Query<&Solver<Run>, With<Atlas>>, mut gizmos: Gizmos) {
    for solver in &runs {
        panel(&mut gizmos, &solver.0.current(), -PANEL_OFFSET);
        panel(&mut gizmos, &solver.0.best(), PANEL_OFFSET);
    }
}

/// Draws one layout with its atlas frame, centered at `center_x`.
fn panel(gizmos: &mut Gizmos, layout: &Layout, center_x: f32) {
    let center = Vec2::new(center_x, PANEL_Y);
    gizmos.rect_2d(center, Vec2::splat(PANEL), FRAME);

    for rect in &layout.rects {
        let (offset, size) = placed(rect);
        gizmos.rect_2d(center + offset, size, color(rect));
    }
}

/// Returns the center offset from the panel center and the size of a rectangle, in logical
/// pixels. Atlas rows grow downwards, world coordinates upwards.
fn placed(rect: &Rect) -> (Vec2, Vec2) {
    let scale = PANEL / atlas_size();
    let size = Vec2::new(to_f32(rect.width), to_f32(rect.height)) * scale;
    let corner = Vec2::new(to_f32(rect.x), to_f32(rect.y)) * scale;
    let half = PANEL / 2.0;
    let offset = Vec2::new(
        corner.x + size.x / 2.0 - half,
        half - corner.y - size.y / 2.0,
    );

    (offset, size)
}

/// Returns the color of a rectangle by its state.
fn color(rect: &Rect) -> Color {
    if rect.overlapping {
        OVERLAPPING
    } else if rect.overflowing {
        OVERFLOWING
    } else {
        PLACED
    }
}

/// Returns the atlas edge length in pixels.
fn atlas_size() -> f32 {
    to_f32(ATLAS)
}

/// Converts a pixel coordinate to `f32`.
fn to_f32(pixels: u32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "atlas coordinates stay far below 2^24"
    )]
    let value = pixels as f32;

    value
}
