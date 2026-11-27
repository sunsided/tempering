//! The tiny domain of the kernel proofs: a ring of three spins.

use rand_core::Rng;

use crate::{Evaluation, Proposal, ReversibleProblem};

/// Number of spins on the ring.
pub(super) const SITES: usize = 3;

/// Largest magnitude of a coupling. Any bound that keeps the energy from overflowing would
/// do; a small one keeps the formulas the solver sees small.
const MAX_COUPLING: i32 = 1 << 7;

/// Three spins on a ring, coupled to their neighbors, with a maintained energy total.
///
/// The energy is the sum of `coupling[i] * spin[i] * spin[i + 1]` around the ring. A move
/// flips one spin, which changes the two terms next to it. The problem keeps a running
/// total and reports a different amount of work per site, so the proofs cover a cache, an
/// incremental delta and uneven work-unit prices at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Ring {
    /// The spins, each `-1` or `1`.
    spins: [i32; SITES],
    /// `couplings[i]` couples spin `i` with spin `(i + 1) % SITES`.
    couplings: [i32; SITES],
    /// Work units reported for a move at each site; zero is allowed and charged as one.
    work: [u8; SITES],
    /// The maintained total, equal to [`Ring::recomputed_energy`] at all times.
    total: i32,
}

impl Ring {
    /// Returns a ring with any spins, couplings and work prices, and a consistent cache.
    pub(super) fn any() -> Self {
        let spins = core::array::from_fn(|_| if kani::any() { 1 } else { -1 });
        let couplings: [i32; SITES] = kani::any();
        kani::assume(
            couplings
                .iter()
                .all(|c| (-MAX_COUPLING..=MAX_COUPLING).contains(c)),
        );
        let work: [u8; SITES] = kani::any();
        kani::assume(work.iter().all(|&units| units <= 3));

        let mut ring = Self {
            spins,
            couplings,
            work,
            total: 0,
        };
        ring.total = ring.recomputed_energy();

        ring
    }

    /// Returns the energy summed from scratch, without the cache.
    pub(super) fn recomputed_energy(&self) -> i32 {
        (0..SITES).map(|site| self.term(site)).sum()
    }

    /// Returns the energy term between `site` and its successor.
    ///
    /// Written as a choice of sign rather than a product: the solver proves linear
    /// formulas in seconds and symbolic products only very slowly.
    fn term(&self, site: usize) -> i32 {
        let coupling = self.couplings[site];

        if self.spins[site] == self.spins[(site + 1) % SITES] {
            coupling
        } else {
            -coupling
        }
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
        let before = (site + SITES - 1) % SITES;
        let delta = -2 * (self.term(before) + self.term(site));

        Evaluation::with_work(delta, u64::from(self.work[site]))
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

/// A proposal that flips whichever site the solver picks.
pub(super) struct AnySite;

impl Proposal<Ring> for AnySite {
    fn propose<R: Rng + ?Sized>(&mut self, _ring: &Ring, _rng: &mut R) -> usize {
        let site: usize = kani::any();
        kani::assume(site < SITES);

        site
    }
}
