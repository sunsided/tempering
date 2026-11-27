//! Runs the three XPBD scenes and prints what they did and what a frame cost.

use std::time::Instant;

use xpbd_scenes::cloth::Compliances;
use xpbd_scenes::{Cloth, Rope, SoftBody};

/// Runs every scene once.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    rope()?;
    cloth()?;
    soft_body()?;

    Ok(())
}

/// Two seconds of a 2 m rope of 40 rigid links.
fn rope() -> Result<(), Box<dyn std::error::Error>> {
    let mut rope = Rope::new(40, 2.0, 0.5);
    let start = Instant::now();
    let summary = rope.simulate(120, 60)?;
    let elapsed = start.elapsed();

    println!("rope: 41 particles, 40 rigid links, 2 s at 60 substeps per frame");
    println!(
        "  worst link stretch {:.2e}, free end at {:.3} m",
        summary.max_stretch, summary.end_height
    );
    println!(
        "  energy {:.4} J -> {:.4} J, {:.1} us per frame",
        summary.initial_energy,
        summary.final_energy,
        elapsed.as_secs_f64() * 1e6 / 120.0
    );

    Ok(())
}

/// Four seconds of a 1 m cloth of 24 x 24 particles, with and without a tight budget.
fn cloth() -> Result<(), Box<dyn std::error::Error>> {
    for budget in [None, Some(40_000)] {
        let mut cloth = Cloth::new(24, 1.0, 0.2, 1.5, Compliances::default());
        let start = Instant::now();
        let summary = cloth.simulate(240, 15, budget)?;
        let elapsed = start.elapsed();

        println!(
            "cloth: 576 particles, {} constraints, 4 s, budget {}",
            cloth.constraint_count(),
            budget.map_or("unlimited".to_owned(), |b| format!(
                "{b} work units per frame"
            ))
        );
        println!(
            "  substeps {}..{}, at most {} work units per frame, {:.1} us per frame",
            summary.frames.min_substeps,
            summary.frames.max_substeps,
            summary.frames.max_work,
            elapsed.as_secs_f64() * 1e6 / 240.0
        );
        println!(
            "  worst stretch {:.2} %, lowest point {:.3} m, top speed {:.3} m/s",
            100.0 * summary.max_stretch,
            summary.lowest,
            summary.top_speed
        );
    }

    Ok(())
}

/// Three seconds of a 4 x 2 x 2 block dropped from half a metre.
fn soft_body() -> Result<(), Box<dyn std::error::Error>> {
    let mut block = SoftBody::new([4, 2, 2], 0.1, 0.5, 2.0, [1e-5, 0.0]);
    let start = Instant::now();
    let summary = block.simulate(180, 10)?;
    let elapsed = start.elapsed();

    println!(
        "soft body: {} tetrahedra, dropped from 0.5 m, 3 s",
        block.tetrahedra()
    );
    println!(
        "  volume {:.4} of rest, resting between {:.4} m and {:.4} m, top speed {:.4} m/s, {:.1} us per frame",
        summary.volume_ratio,
        summary.lowest,
        summary.highest,
        summary.top_speed,
        elapsed.as_secs_f64() * 1e6 / 180.0
    );

    Ok(())
}
