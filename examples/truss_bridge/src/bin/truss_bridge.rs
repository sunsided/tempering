//! Anneals the truss bridge in frames and prints what a HUD would show.
//!
//! ```sh
//! cargo run --release -p truss-bridge --features std
//! cargo run --release -p truss-bridge --features std -- --svg > bridge.svg
//! cargo run --release -p truss-bridge --features std -- --seed 7
//! ```

use std::fmt::Write as _;

use temper_san::Budget;
use truss_bridge::analysis::Response;
use truss_bridge::layout::{COLUMNS, NODES, PIN, ROLLER, ROWS, is_anchor, node};
use truss_bridge::view::{Member, members};
use truss_bridge::{Design, Error, Frame, Outcome, Session, Settings, Terms};

/// Stiffness operator applications one frame may spend.
const FRAME_BUDGET: u64 = 20_000;

/// Number of frames between two printed rows.
const PRINT_EVERY: u32 = 20;

/// What the command line asked for.
struct Arguments {
    /// Print the best design as an SVG drawing instead of the table.
    svg: bool,
    /// Seed of the run.
    seed: u64,
    /// Number of proposals of the run.
    steps: u64,
}

impl Arguments {
    /// Reads `--svg`, `--seed <number>` and `--steps <number>` from the command line;
    /// anything else is ignored.
    fn parse() -> Self {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let number = |flag: &str| {
            arguments
                .iter()
                .position(|argument| argument == flag)
                .and_then(|index| arguments.get(index + 1))
                .and_then(|value| value.parse().ok())
        };

        Self {
            svg: arguments.iter().any(|argument| argument == "--svg"),
            seed: number("--seed").unwrap_or(Settings::default().seed),
            steps: number("--steps").unwrap_or(Settings::default().steps),
        }
    }
}

/// Runs the documented scenario and prints the frame table and the result, or the best
/// design as SVG.
fn main() -> Result<(), Error> {
    let arguments = Arguments::parse();
    let settings = Settings {
        seed: arguments.seed,
        steps: arguments.steps,
        ..Settings::default()
    };
    let mut session = Session::new(&settings)?;
    let frames = run(&mut session, !arguments.svg)?;
    let outcome = session.finish();

    if arguments.svg {
        let bridge = session.bridge();
        print!("{}", svg(bridge.design(), bridge.response()));
    } else {
        print_outcome(&session, &outcome, frames);
    }

    Ok(())
}

/// Advances the session frame by frame until it is finished and returns the frame count.
fn run(session: &mut Session, print: bool) -> Result<u32, Error> {
    let mut frames = 0;

    if print {
        println!(
            "{:>6} {:>7} {:>10} {:>10} {:>8} {:>5} {:>5} {:>7} {:>9} {:>7}",
            "frame", "step", "energy", "best", "temp", "acc", "rej", "solves", "fem iter", "work"
        );
    }

    while !session.is_finished() {
        let frame = session.frame(&mut Budget::WorkUnits(FRAME_BUDGET))?;
        frames += 1;

        if print && (frames % PRINT_EVERY == 1 || frame.finished) {
            print_frame(frames, &frame);
        }
    }

    Ok(frames)
}

/// Prints one row of the frame table: the numbers of a HUD.
fn print_frame(index: u32, frame: &Frame) {
    println!(
        "{:>6} {:>7} {:>10.1} {:>10.1} {:>8.2} {:>5} {:>5} {:>7} {:>9} {:>7}",
        index,
        frame.step,
        frame.energy,
        frame.best_energy,
        frame.temperature,
        frame.accepted,
        frame.rejected,
        frame.fem_solves,
        frame.fem_iterations,
        frame.work_units,
    );
}

/// Prints the initial and the best design side by side, and the members of the best one.
fn print_outcome(session: &Session, outcome: &Outcome, frames: u32) {
    let bridge = session.bridge();
    let stats = session.state().stats;

    println!();
    println!("{:<22} {:>12} {:>12}", "", "initial", "best");
    print_terms(&outcome.initial, &outcome.best);
    println!(
        "{:<22} {:>12.1} {:>12.1}",
        "energy (kg)", outcome.initial_energy, outcome.best_energy
    );
    println!();
    println!(
        "best design after {} of {} proposals, {} frames of at most {FRAME_BUDGET} work units",
        outcome.best_step,
        session.state().step,
        frames
    );
    println!(
        "{} accepted, {} rejected; {} solves, {} CG iterations ({:.1} per solve)",
        stats.accepted,
        stats.rejected,
        outcome.effort.solves,
        outcome.effort.iterations,
        ratio(outcome.effort.iterations, outcome.effort.solves),
    );
    println!(
        "{} members, peak displacement {:.1} mm",
        bridge.design().member_count(),
        bridge.response().peak_displacement() * 1000.0
    );
    println!();
    print_members(bridge.design(), bridge.response());
}

/// Prints the objective terms of two designs as rows of a table.
fn print_terms(initial: &Terms, best: &Terms) {
    println!(
        "{:<22} {:>12.1} {:>12.1}",
        "mass (kg)", initial.mass, best.mass
    );
    println!(
        "{:<22} {:>12.1} {:>12.1}",
        "compliance (J)", initial.compliance, best.compliance
    );
    println!(
        "{:<22} {:>12.3} {:>12.3}",
        "overstress", initial.overstress, best.overstress
    );
    println!(
        "{:<22} {:>12} {:>12}",
        "connectivity defects", initial.defects, best.defects
    );
}

/// Prints every present member with its profile and stress.
fn print_members(design: &Design, response: &Response) {
    println!(
        "{:>6} {:>8} {:>7} {:>9} {:>12} {:>6}",
        "member", "joints", "profile", "length m", "stress MPa", "use %"
    );

    for member in members(design, response) {
        println!(
            "{:>6} {:>8} {:>7} {:>9.2} {:>12.1} {:>6.0}",
            member.index,
            format!("{}-{}", member.ends[0], member.ends[1]),
            member.profile.name,
            design.length(member.index),
            member.stress / 1.0e6,
            member.utilization() * 100.0,
        );
    }
}

/// Returns `numerator / denominator` as a float, for display.
fn ratio(numerator: u64, denominator: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "counters of a demo run are far below 2^53, and the value is only printed"
    )]
    let ratio = numerator as f64 / denominator.max(1) as f64;

    ratio
}

/// Pixels per meter of the drawing.
const SCALE: f64 = 60.0;

/// Margin around the drawing in pixels.
const MARGIN: f64 = 50.0;

/// Factor by which displacements are exaggerated in the deformed shape.
const EXAGGERATION: f64 = 40.0;

/// Returns the width and height of the joint grid in meters.
fn extent() -> [f64; 2] {
    Design::ground_structure().position(node(COLUMNS - 1, ROWS - 1))
}

/// Maps a position in meters to pixel coordinates, y pointing down, with one meter of
/// room around the grid.
fn pixel(position: [f64; 2]) -> [f64; 2] {
    let top = extent()[1] + 1.0;

    [
        MARGIN + SCALE * (position[0] + 1.0),
        MARGIN + SCALE * (top - position[1]),
    ]
}

/// Draws the design with its stresses: line width by area, color by tension or
/// compression, opacity by utilization, and the exaggerated deformed shape in gray.
fn svg(design: &Design, response: &Response) -> String {
    let [span, rise] = extent();
    let width = 2.0 * MARGIN + SCALE * (span + 2.0);
    let height = 2.0 * MARGIN + SCALE * (rise + 2.0);
    let mut out = String::new();

    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0} {height:.0}" font-family="sans-serif" font-size="13">"#
    );
    let _ = writeln!(
        out,
        r##"<rect width="100%" height="100%" fill="#ffffff"/>"##
    );

    for member in members(design, response) {
        draw_deformed(&mut out, &member, response);
    }

    for member in members(design, response) {
        draw_member(&mut out, &member);
    }

    draw_joints(&mut out, design);
    draw_legend(&mut out, height);
    out.push_str("</svg>\n");

    out
}

/// Draws the exaggerated deformed position of one member as a thin gray line.
fn draw_deformed(out: &mut String, member: &Member, response: &Response) {
    let [from, to] = member.displaced(response, EXAGGERATION).map(pixel);
    let _ = writeln!(
        out,
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#b0b0b0" stroke-width="1" stroke-dasharray="4 3"/>"##,
        from[0], from[1], to[0], to[1]
    );
}

/// Draws one member: blue in tension, red in compression, wider for larger areas, more
/// opaque the closer it is to its allowable stress.
fn draw_member(out: &mut String, member: &Member) {
    let [from, to] = [pixel(member.from), pixel(member.to)];
    let color = if member.is_in_tension() {
        "#1f5fbf"
    } else {
        "#c0392b"
    };
    let width = 2.0 + member.profile.area * 2.0e3;
    let opacity = 0.35 + 0.65 * member.utilization().min(1.0);
    let dash = if member.profile.name.starts_with("Al") {
        r#" stroke-dasharray="10 3""#
    } else {
        ""
    };

    let _ = writeln!(
        out,
        r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{color}" stroke-width="{width:.1}" stroke-opacity="{opacity:.2}" stroke-linecap="round"{dash}><title>{} {:.0} MPa</title></line>"#,
        from[0],
        from[1],
        to[0],
        to[1],
        member.profile.name,
        member.stress / 1.0e6
    );
}

/// Draws the joints that carry a load, a support or a member.
fn draw_joints(out: &mut String, design: &Design) {
    let zero = Response::ZERO;
    let used = |node: usize| members(design, &zero).any(|member| member.ends.contains(&node));

    for node in (0..NODES).filter(|&node| is_anchor(node) || used(node)) {
        let [x, y] = pixel(design.position(node));
        let _ = writeln!(
            out,
            r##"<circle cx="{x:.1}" cy="{y:.1}" r="4" fill="#222222"/>"##
        );

        if node == PIN || node == ROLLER {
            let _ = writeln!(
                out,
                r##"<path d="M {x:.1} {y:.1} l -10 18 h 20 z" fill="none" stroke="#222222" stroke-width="1.5"/>"##
            );
        } else if is_anchor(node) {
            let _ = writeln!(
                out,
                r##"<path d="M {x:.1} {:.1} v 22 m -5 -8 l 5 8 l 5 -8" fill="none" stroke="#222222" stroke-width="1.5"/>"##,
                y + 6.0
            );
        }
    }
}

/// Explains colors and line styles below the drawing.
fn draw_legend(out: &mut String, height: f64) {
    let y = height - 18.0;
    let _ = writeln!(
        out,
        r##"<text x="{MARGIN}" y="{y:.0}" fill="#222222"><tspan fill="#1f5fbf">■</tspan> tension  <tspan fill="#c0392b">■</tspan> compression  ·  solid: steel, dashed: aluminium  ·  width: area  ·  opacity: utilization  ·  gray: deformed shape ×{EXAGGERATION:.0}</text>"##
    );
}
