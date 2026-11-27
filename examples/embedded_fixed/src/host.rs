//! The hosted front end: prints the golden run for a person to read.

use std::process::ExitCode;

use embedded_fixed::{GOLDEN_1024, LOAD, Outcome, SEED, SLOTS, TASKS, anneal};

/// Runs the 1024-proposal golden run, prints it and reports whether it matched the record.
pub fn report() -> ExitCode {
    let mut state = [0; TASKS];
    let mut best = [0; TASKS];

    let Ok(outcome) = anneal(&mut state, &mut best, SEED, GOLDEN_1024.steps) else {
        println!("the annealer reported an error");
        return ExitCode::FAILURE;
    };

    print_outcome(&outcome);
    print_slots(&state);

    if outcome == GOLDEN_1024 {
        println!("matches the golden outcome");
        ExitCode::SUCCESS
    } else {
        println!("DIFFERS from the golden outcome: {GOLDEN_1024:?}");
        ExitCode::FAILURE
    }
}

/// Prints the counters and energies of a run.
fn print_outcome(outcome: &Outcome) {
    println!("proposals      {}", outcome.steps);
    println!(
        "accepted       {} ({} uphill)",
        outcome.accepted, outcome.uphill
    );
    println!("final energy   {}", outcome.final_energy);
    println!(
        "best energy    {} (after step {})",
        outcome.best_energy, outcome.best_step
    );
    println!("peak load      {}", outcome.peak_load);
    println!("conflicts      {}", outcome.conflicts);
    println!("digest         {:#010x}", outcome.digest);
}

/// Prints the tasks of every slot with the slot's summed load.
fn print_slots(assignment: &[u8; TASKS]) {
    for slot in 0..SLOTS {
        let tasks = (0..TASKS).filter(|&task| usize::from(assignment[task]) == slot);
        let load: u32 = tasks.clone().map(|task| u32::from(LOAD[task])).sum();
        let names: Vec<String> = tasks.map(|task| task.to_string()).collect();

        println!("slot {slot}  load {load:>3}  tasks {}", names.join(" "));
    }
}
