//! A small annealing problem whose every parameter comes from the fuzzer.

use rand_core::Rng;
use temper_san::{Evaluation, FixedLogProbability, HastingsProposal, Proposed, ReversibleProblem};

/// Spins on a ring with fuzzer-chosen couplings, a maintained energy and uneven work prices.
///
/// The energy is the sum of `coupling[i] * spin[i] * spin[i + 1]` around the ring. A move
/// flips one spin. The running total makes a wrong delta visible: it drifts away from
/// [`Ring::recomputed_energy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ring {
    /// The spins, each `-1` or `1`. Never shorter than two.
    spins: Vec<i32>,
    /// `couplings[i]` couples spin `i` with its successor. Same length as `spins`.
    couplings: Vec<i32>,
    /// The maintained total, equal to [`Ring::recomputed_energy`] at all times.
    total: i32,
}

impl Ring {
    /// Builds a ring with one spin per coupling, all spins up.
    ///
    /// Returns `None` for fewer than two couplings.
    #[must_use]
    pub fn new(couplings: &[i16]) -> Option<Self> {
        if couplings.len() < 2 {
            return None;
        }

        let mut ring = Self {
            spins: vec![1; couplings.len()],
            couplings: couplings.iter().copied().map(i32::from).collect(),
            total: 0,
        };
        ring.total = ring.recomputed_energy();

        Some(ring)
    }

    /// Number of spins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.spins.len()
    }

    /// Returns `true` if the ring has no spins, which [`Ring::new`] rules out.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spins.is_empty()
    }

    /// Returns the energy summed from scratch, without the maintained total.
    #[must_use]
    pub fn recomputed_energy(&self) -> i32 {
        (0..self.len()).map(|site| self.term(site)).sum()
    }

    /// Returns the energy term between `site` and its successor.
    fn term(&self, site: usize) -> i32 {
        self.couplings[site] * self.spins[site] * self.spins[(site + 1) % self.len()]
    }
}

impl ReversibleProblem for Ring {
    type Move = usize;
    type Undo = (usize, i32);
    type Energy = i32;

    fn energy(&self) -> i32 {
        self.total
    }

    fn evaluate(&self, &site: &usize) -> Evaluation<i32> {
        let before = (site + self.len() - 1) % self.len();
        let delta = -2 * (self.term(before) + self.term(site));
        let work = u64::try_from(site % 4).expect("a remainder of four fits");

        Evaluation::with_work(delta, work)
    }

    fn apply(&mut self, &site: &usize, delta: i32) -> (usize, i32) {
        let previous = self.total;
        self.spins[site] = -self.spins[site];
        self.total += delta;

        (site, previous)
    }

    fn undo(&mut self, (site, previous): (usize, i32)) {
        self.spins[site] = -self.spins[site];
        self.total = previous;
    }
}

/// A proposal that picks a site from the generator and claims fuzzer-chosen probabilities.
///
/// The claimed log-probabilities need not describe the real kernel. The annealer has to
/// stay consistent for any pair, including "never": it may reject or report an error, but
/// it must not panic, lose a pending proposal or drift from the true energy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claimed {
    /// Raw Q15.16 log-probability pairs `(forward, reverse)`, cycled through per proposal.
    pub claims: Vec<(i32, i32)>,
    /// Number of proposals made so far.
    pub made: usize,
}

impl HastingsProposal<Ring> for Claimed {
    fn propose<R: Rng + ?Sized>(
        &mut self,
        problem: &Ring,
        rng: &mut R,
    ) -> Proposed<usize, FixedLogProbability> {
        let spins = u64::try_from(problem.len()).expect("a ring length fits in 64 bits");
        let site = usize::try_from(rng.next_u64() % spins).expect("below the length");
        let (forward, reverse) = if self.claims.is_empty() {
            (0, 0)
        } else {
            self.claims[self.made % self.claims.len()]
        };
        self.made += 1;

        Proposed {
            mv: site,
            log_q_forward: FixedLogProbability::from_bits(forward),
            log_q_reverse: FixedLogProbability::from_bits(reverse),
        }
    }
}
