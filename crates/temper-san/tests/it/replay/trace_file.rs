//! The text format of a replay fixture.

use std::fmt::Write as _;

/// One step of a recorded run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// Index of the step, counted from zero.
    pub step: u64,
    /// Identifier of the proposed move; what it encodes is up to the run.
    pub proposal: u32,
    /// Whether the move was accepted.
    pub accepted: bool,
    /// Bit pattern of the energy after the step.
    pub energy: u64,
    /// Bit pattern of the temperature the step was decided at.
    pub temperature: u64,
    /// Bit pattern of the best energy seen up to and including the step.
    pub best: u64,
    /// The three numbers in readable form. Not compared; it only makes diffs legible.
    pub note: String,
}

/// A recorded run: how it was seeded, where it started and what happened at every step.
///
/// Numbers are stored as the bit patterns of their in-memory representation, so that the
/// file says exactly what a run computed and reading it back needs no float parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    /// Seed of the random number generator.
    pub seed: u64,
    /// Bit pattern of the energy before the first step.
    pub initial: u64,
    /// The steps, in order.
    pub records: Vec<Record>,
}

/// How the numbers of two traces are compared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Numbers {
    /// Bit patterns must be equal.
    Exact,
    /// Bit patterns are `f64` values that may differ by this relative tolerance.
    Within(f64),
}

impl Numbers {
    /// Returns `true` if two bit patterns agree under this rule.
    fn agree(self, actual: u64, expected: u64) -> bool {
        match self {
            Self::Exact => actual == expected,
            Self::Within(tolerance) => {
                let (actual, expected) = (f64::from_bits(actual), f64::from_bits(expected));

                (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
            }
        }
    }
}

impl Trace {
    /// Renders the trace as the text of a fixture file.
    ///
    /// `title` becomes the first comment line and should say what was run.
    pub fn render(&self, title: &str) -> String {
        let mut text = format!(
            "# {title}\n\
             # Regenerate with TEMPER_BLESS=1 cargo test -p temper-san --test it replay\n\
             # Columns: step, proposal id, A(ccepted) or R(ejected), then the bit patterns of\n\
             # the energy after the step, the temperature and the best energy so far.\n\
             seed {:#018x}\n\
             initial {:#018x}\n",
            self.seed, self.initial
        );

        for record in &self.records {
            writeln!(
                text,
                "{} {} {} {:#018x} {:#018x} {:#018x}  # {}",
                record.step,
                record.proposal,
                if record.accepted { 'A' } else { 'R' },
                record.energy,
                record.temperature,
                record.best,
                record.note
            )
            .expect("writing to a string cannot fail");
        }

        text
    }

    /// Parses the text of a fixture file.
    ///
    /// # Panics
    ///
    /// Panics with the offending line if the text is not a fixture.
    pub fn parse(text: &str) -> Self {
        let mut trace = Self {
            seed: 0,
            initial: 0,
            records: Vec::new(),
        };

        for line in text.lines() {
            let (data, note) = line.split_once('#').unwrap_or((line, ""));
            let fields: Vec<&str> = data.split_whitespace().collect();

            match fields[..] {
                [] => {}
                ["seed", seed] => trace.seed = bits(seed),
                ["initial", initial] => trace.initial = bits(initial),
                [step, proposal, verdict, energy, temperature, best] => {
                    trace.records.push(Record {
                        step: step.parse().expect("a step index"),
                        proposal: proposal.parse().expect("a proposal id"),
                        accepted: verdict == "A",
                        energy: bits(energy),
                        temperature: bits(temperature),
                        best: bits(best),
                        note: note.trim().to_owned(),
                    });
                }
                _ => panic!("not a line of a replay fixture: {line:?}"),
            }
        }

        trace
    }

    /// Asserts that this trace replays `expected`.
    ///
    /// The seed, the number of steps, every proposal and every decision must be equal.
    /// Energies and temperatures are compared as `numbers` says.
    ///
    /// # Panics
    ///
    /// Panics at the first difference and names the step.
    pub fn assert_replays(&self, expected: &Self, numbers: Numbers) {
        assert_eq!(self.seed, expected.seed, "seed");
        assert!(
            numbers.agree(self.initial, expected.initial),
            "initial energy: {:#018x} recorded, {:#018x} now",
            expected.initial,
            self.initial
        );
        assert_eq!(self.records.len(), expected.records.len(), "step count");

        for (actual, expected) in self.records.iter().zip(&expected.records) {
            let decisions_agree = (actual.step, actual.proposal, actual.accepted)
                == (expected.step, expected.proposal, expected.accepted);
            let numbers_agree = numbers.agree(actual.energy, expected.energy)
                && numbers.agree(actual.temperature, expected.temperature)
                && numbers.agree(actual.best, expected.best);

            assert!(
                decisions_agree && numbers_agree,
                "the run left the recorded trace at step {}:\n recorded {expected:?}\n      now {actual:?}",
                expected.step
            );
        }
    }
}

/// Parses a bit pattern written as `0x` followed by hexadecimal digits.
fn bits(field: &str) -> u64 {
    let digits = field
        .strip_prefix("0x")
        .expect("bit patterns are written with a 0x prefix");

    u64::from_str_radix(digits, 16).expect("a hexadecimal bit pattern")
}
