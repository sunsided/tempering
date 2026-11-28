//! The moves of the placement: exchange two zones, or move one zone to another cell.

use rand_core::Rng;
use temper_san::Proposal;
use temper_san::moves::Swap;
use temper_san::moves::index::below;

use crate::{ZONES, Zones};

/// A change of the placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZoneMove {
    /// Exchange the cells of two zones.
    Swap(Swap),
    /// Move `zone` from cell `from` to the free cell `to`.
    Place {
        /// The zone that moves.
        zone: usize,
        /// Its cell before the move.
        from: u16,
        /// Its cell after the move; free before the move.
        to: u16,
    },
}

impl ZoneMove {
    /// Returns the move that undoes this one.
    #[must_use]
    pub const fn inverse(&self) -> Self {
        match *self {
            Self::Swap(swap) => Self::Swap(swap),
            Self::Place { zone, from, to } => Self::Place {
                zone,
                from: to,
                to: from,
            },
        }
    }

    /// Returns a key shared by the move and its inverse, for tabu search: the zones it
    /// touches.
    #[must_use]
    pub const fn zones(&self) -> (usize, usize) {
        match *self {
            Self::Swap(swap) => (swap.first(), swap.second()),
            Self::Place { zone, .. } => (zone, zone),
        }
    }
}

impl From<Swap> for ZoneMove {
    fn from(swap: Swap) -> Self {
        Self::Swap(swap)
    }
}

/// Proposes to move a uniformly chosen zone to a uniformly chosen cell.
///
/// If the cell is taken by another zone, the two zones exchange cells instead, which keeps
/// the placement injective. Both cases are symmetric: the move back is drawn with the same
/// probability. Drawing the zone's own cell proposes a no-op swap.
///
/// Draws two words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Places;

impl<const N: usize> Proposal<Zones<'_, N>> for Places {
    fn propose<R: Rng + ?Sized>(&mut self, zones: &Zones<'_, N>, rng: &mut R) -> ZoneMove {
        let zone = below(rng, ZONES);
        let cell = below(rng, N);
        let from = zones.cells()[zone];
        let to = u16::try_from(cell).expect("cell indices fit u16, checked by the maze");

        match zones.zone_at(cell) {
            Some(other) => Swap::new(zone, other).into(),
            None => ZoneMove::Place { zone, from, to },
        }
    }
}
