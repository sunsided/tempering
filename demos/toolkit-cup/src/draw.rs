//! Drawing: the temperature field of the cup, a colour legend, the history plot and the HUD.
//!
//! The screen layout, left to right: the cut through the cup with every node coloured by
//! its temperature, the legend, then the mean temperatures of cup and liquid over time with
//! the equilibrium they approach.

use game_toolkit::prelude::*;
use toolkit_cup::geometry::{BOTTOM, FILL, HANDLE_CENTRE, HANDLE_OUTER, HEIGHT, WALL, WIDTH};
use toolkit_cup::heat::{COLD, HOT};
use toolkit_cup::{Region, Simulation};

/// Background colour.
const BACKGROUND: [f32; 4] = [0.07, 0.08, 0.1, 1.0];

/// Colour of text and axes.
const INK: [f32; 4] = [0.85, 0.87, 0.9, 1.0];

/// Colour of secondary text and grid lines.
const FAINT: [f32; 4] = [0.45, 0.48, 0.52, 1.0];

/// Colour of the cup's curve in the plot.
const CUP_COLOUR: [f32; 4] = [1.0, 0.62, 0.25, 1.0];

/// Colour of the liquid's curve in the plot.
const LIQUID_COLOUR: [f32; 4] = [0.35, 0.75, 1.0, 1.0];

/// Stops of the temperature colour map, cold to hot.
const STOPS: [[f32; 3]; 5] = [
    [0.10, 0.15, 0.45],
    [0.15, 0.55, 0.75],
    [0.95, 0.85, 0.35],
    [0.95, 0.45, 0.15],
    [0.75, 0.10, 0.10],
];

/// Margin around the drawing, in pixels.
const MARGIN: f32 = 50.0;

/// Shortest time axis of the plot, in seconds: the first eight minutes.
const MIN_PLOT_SECONDS: f64 = 480.0;

/// Simulated seconds between two recorded history samples.
const SAMPLE_SECONDS: f64 = 1.0;

/// Mean temperatures over time.
#[derive(Debug, Default)]
pub struct History {
    /// Samples of `[time in s, cup mean in °C, liquid mean in °C]`, time ascending.
    samples: Vec<[f64; 3]>,
}

impl History {
    /// Records the means at `time`, unless the last sample is less than
    /// [`SAMPLE_SECONDS`] older.
    pub fn record(&mut self, time: f64, cup: f64, liquid: f64) {
        let due = self
            .samples
            .last()
            .is_none_or(|[last, ..]| time - last >= SAMPLE_SECONDS);

        if due {
            self.samples.push([time, cup, liquid]);
        }
    }
}

/// What the HUD reports besides the simulation itself.
#[derive(Debug, Clone, Copy)]
pub struct Status {
    /// Simulated seconds per drawn frame.
    pub seconds_per_frame: f64,
    /// Conjugate gradient iterations of the last step.
    pub iterations: u32,
    /// Whether the simulation is halted.
    pub paused: bool,
    /// Whether the liquid is in the cup; before that the cup stands empty and cold.
    pub poured: bool,
}

/// A rectangle on screen: top-left corner and size, in pixels.
#[derive(Debug, Clone, Copy)]
struct Area {
    /// Top-left corner.
    origin: [f32; 2],
    /// Width and height.
    size: [f32; 2],
}

/// Draws the whole frame.
pub fn scene(
    painter: &mut Painter<'_>,
    [width, height]: [f32; 2],
    simulation: &Simulation,
    history: &History,
    status: &Status,
) {
    painter.clear(BACKGROUND);

    let field = field_area(height);
    let legend_left = field.origin[0] + field.size[0] + 30.0;
    let plot_left = legend_left + 130.0;
    let plot = Area {
        origin: [plot_left, MARGIN + 30.0],
        size: [width - plot_left - MARGIN, height - 2.0 * MARGIN - 210.0],
    };

    temperature_field(painter, field, simulation, status.poured);
    legend(painter, [legend_left, field.origin[1]], field.size[1]);
    plot_history(painter, plot, history, simulation.equilibrium());
    hud(
        painter,
        [plot_left, plot.origin[1] + plot.size[1] + 50.0],
        simulation,
        status,
    );
}

/// Returns the screen area of the cup: as tall as the window allows, at the left.
fn field_area(height: f32) -> Area {
    let tall = height - 2.0 * MARGIN;
    let scale = tall / narrow(HEIGHT);

    Area {
        origin: [MARGIN, MARGIN],
        size: [narrow(HANDLE_CENTRE[0] + HANDLE_OUTER) * scale, tall],
    }
}

/// Draws the cup with every node coloured by its temperature, and names the two regions.
/// Before the liquid is `poured`, only the cold, empty cup is drawn.
fn temperature_field(painter: &mut Painter<'_>, area: Area, simulation: &Simulation, poured: bool) {
    let cup = simulation.cup();
    let scale = area.size[1] / narrow(HEIGHT);
    let bottom = area.origin[1] + area.size[1];
    let to_screen = |[x, y]: [f64; 2]| {
        [
            area.origin[0] + narrow(x) * scale,
            bottom - narrow(y) * scale,
        ]
    };
    let vertices: Vec<[f32; 2]> = cup.nodes.iter().copied().map(to_screen).collect();
    let indices: Vec<u32> = cup
        .cells
        .iter()
        .zip(&cup.regions)
        .filter(|(_, region)| poured || **region == Region::Wall)
        .flat_map(|(cell, _)| *cell)
        .collect();
    let colours: Vec<[f32; 4]> = simulation
        .temperatures()
        .iter()
        .map(|&t| palette(if poured { t } else { COLD }))
        .collect();

    painter.triangles_colored(&vertices, &indices, &colours, 0_i16);
    outline(painter, to_screen);

    let label_y = bottom + 12.0;
    painter.text([area.origin[0], label_y], "porcelain wall", 16.0, FAINT);
    painter.text(
        [
            area.origin[0] + area.size[0] * 0.3,
            area.origin[1] + area.size[1] * 0.45,
        ],
        if poured {
            "liquid"
        } else {
            "empty: press P to pour"
        },
        18.0,
        INK,
    );
}

/// Traces the outside of the cup and the wall-liquid interface, so the wall stays visible
/// once it is as warm as the liquid.
fn outline(painter: &mut Painter<'_>, to_screen: impl Fn([f64; 2]) -> [f32; 2]) {
    let outside = [
        [WALL, HEIGHT],
        [0.0, HEIGHT],
        [0.0, 0.0],
        [WIDTH, 0.0],
        [WIDTH, HEIGHT],
    ];
    let inside = [
        [WALL, HEIGHT],
        [WALL, BOTTOM],
        [WIDTH - WALL, BOTTOM],
        [WIDTH - WALL, HEIGHT],
        [WIDTH, HEIGHT],
    ];
    let surface = [[WALL, FILL], [WIDTH - WALL, FILL]];

    for polyline in [&outside[..], &inside[..], &surface[..]] {
        for pair in polyline.windows(2) {
            painter.line(to_screen(pair[0]), to_screen(pair[1]), 1.5, INK);
        }
    }
}

/// Draws the colour legend from [`COLD`] to [`HOT`] at `top_left`, `height` pixels tall.
fn legend(painter: &mut Painter<'_>, [left, top]: [f32; 2], height: f32) {
    let width = 20.0;
    let bands = 32_u8;

    for band in 0..bands {
        let fraction = f64::from(band) / f64::from(bands);
        let band_height = height / f32::from(bands);
        let y = top + height - band_height * (f32::from(band) + 1.0);

        painter.rect(
            [left, y],
            [width, band_height + 0.5],
            palette(COLD + fraction * (HOT - COLD)),
        );
    }

    for degrees in (20..=90).step_by(10) {
        let fraction = (f64::from(degrees) - COLD) / (HOT - COLD);
        let y = top + height - narrow(fraction) * height - 8.0;

        painter.text([left + width + 6.0, y], &format!("{degrees} °C"), 14.0, INK);
    }
}

/// Plots the mean temperatures of cup and liquid over time, with the equilibrium dashed.
fn plot_history(painter: &mut Painter<'_>, area: Area, history: &History, equilibrium: f64) {
    let end = history
        .samples
        .last()
        .map_or(MIN_PLOT_SECONDS, |[time, ..]| time.max(MIN_PLOT_SECONDS));
    let to_screen = |time: f64, degrees: f64| {
        [
            area.origin[0] + narrow(time / end) * area.size[0],
            area.origin[1] + area.size[1] - narrow((degrees - COLD) / (HOT - COLD)) * area.size[1],
        ]
    };

    axes(painter, area, end);
    dashed_level(
        painter,
        to_screen(0.0, equilibrium),
        to_screen(end, equilibrium),
    );
    curve(painter, &history.samples, 1, CUP_COLOUR, to_screen);
    curve(painter, &history.samples, 2, LIQUID_COLOUR, to_screen);

    painter.text(
        [area.origin[0], area.origin[1] - 30.0],
        "mean temperature",
        18.0,
        INK,
    );
    painter.text(
        [area.origin[0] + 180.0, area.origin[1] - 28.0],
        "cup",
        16.0,
        CUP_COLOUR,
    );
    painter.text(
        [area.origin[0] + 225.0, area.origin[1] - 28.0],
        "liquid",
        16.0,
        LIQUID_COLOUR,
    );
    painter.text(
        [area.origin[0] + 290.0, area.origin[1] - 28.0],
        "- - equilibrium",
        16.0,
        FAINT,
    );
}

/// Draws the frame of the plot with grid lines every 10 °C and time labels.
fn axes(painter: &mut Painter<'_>, area: Area, end: f64) {
    let [left, top] = area.origin;
    let [width, height] = area.size;

    for degrees in (20..=90).step_by(10) {
        let fraction = (f64::from(degrees) - COLD) / (HOT - COLD);
        let y = top + height - narrow(fraction) * height;

        painter.line([left, y], [left + width, y], 1.0, FAINT);
        painter.text([left - 34.0, y - 8.0], &format!("{degrees}"), 14.0, FAINT);
    }

    for quarter in 0..=4_u8 {
        let fraction = f32::from(quarter) / 4.0;
        let x = left + fraction * width;
        let minutes = end * f64::from(fraction) / 60.0;

        painter.text(
            [x - 12.0, top + height + 6.0],
            &format!("{minutes:.0} min"),
            14.0,
            FAINT,
        );
    }

    painter.line([left, top], [left, top + height], 1.5, INK);
    painter.line([left, top + height], [left + width, top + height], 1.5, INK);
}

/// Draws a horizontal dashed line from `from` to `to`.
fn dashed_level(painter: &mut Painter<'_>, from: [f32; 2], to: [f32; 2]) {
    let dash = 8.0;
    let mut x = from[0];

    while x < to[0] {
        painter.line([x, from[1]], [(x + dash).min(to[0]), from[1]], 1.5, FAINT);
        x += 2.0 * dash;
    }
}

/// Draws column `column` of `samples` against time as a polyline.
fn curve(
    painter: &mut Painter<'_>,
    samples: &[[f64; 3]],
    column: usize,
    colour: [f32; 4],
    to_screen: impl Fn(f64, f64) -> [f32; 2],
) {
    for pair in samples.windows(2) {
        let from = to_screen(pair[0][0], pair[0][column]);
        let to = to_screen(pair[1][0], pair[1][column]);

        painter.line(from, to, 2.5, colour);
    }
}

/// Writes the figures of the run and the key bindings below the plot.
fn hud(painter: &mut Painter<'_>, [left, top]: [f32; 2], simulation: &Simulation, status: &Status) {
    let time = simulation.time();
    let means = if status.poured {
        format!(
            "cup {:.1} °C   liquid {:.1} °C   equilibrium {:.1} °C",
            simulation.mean_of(Region::Wall),
            simulation.mean_of(Region::Liquid),
            simulation.equilibrium(),
        )
    } else {
        format!("cup {COLD:.1} °C, empty   liquid {HOT:.1} °C, waiting to be poured")
    };
    let lines = [
        format!(
            "t = {:02.0}:{:02.0} min  ({:.2} s per frame{})",
            (time / 60.0).floor(),
            time % 60.0,
            status.seconds_per_frame,
            if status.paused { ", paused" } else { "" },
        ),
        means,
        format!(
            "{} nodes, {} CG iterations per step",
            simulation.temperatures().len(),
            status.iterations,
        ),
        "P pour  Space pause  Up/Down speed  R empty  F12 screenshot".to_owned(),
    ];

    for (row, line) in (0_u8..).zip(&lines) {
        let colour = if row == 3 { FAINT } else { INK };

        painter.text([left, top + 26.0 * f32::from(row)], line, 17.0, colour);
    }
}

/// Maps a temperature to the colour map, clamped to [`COLD`]..[`HOT`].
fn palette(degrees: f64) -> [f32; 4] {
    let scaled = ((degrees - COLD) / (HOT - COLD)).clamp(0.0, 1.0) * 4.0;
    let lower = [1.0, 2.0, 3.0]
        .iter()
        .take_while(|&&stop| scaled >= stop)
        .count();
    let weight = narrow(scaled - [0.0, 1.0, 2.0, 3.0][lower]);
    let [a, b] = [STOPS[lower], STOPS[lower + 1]];

    [
        a[0] + weight * (b[0] - a[0]),
        a[1] + weight * (b[1] - a[1]),
        a[2] + weight * (b[2] - a[2]),
        1.0,
    ]
}

/// Converts a length, ratio or coordinate to `f32` for drawing.
pub fn narrow(value: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "drawing coordinates do not need double precision"
    )]
    let narrowed = value as f32;

    narrowed
}
