//! The objective: mass, compliance, a stress penalty and a connectivity penalty.

/// What one unit of each penalized quantity costs, in kilograms of structure.
///
/// The energy the annealer minimizes is a mass. The weights say how many kilograms the
/// designer would add to remove one joule of compliance, one unit of overstress or one
/// connectivity defect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    /// Kilograms per joule of compliance.
    pub compliance: f64,
    /// Kilograms per unit of overstress, see [`Terms::overstress`].
    pub stress: f64,
    /// Kilograms per connectivity defect.
    pub connectivity: f64,
}

impl Default for Weights {
    /// 0.1 kg per joule, 2 000 kg per unit of overstress, 5 000 kg per defect.
    ///
    /// The ground structure in the heaviest profile weighs about 4.1 t and stores about
    /// 1 100 J. With these weights a member is worth keeping if removing it would add more
    /// than ten joules of compliance per kilogram saved; a member that is 10 % overstressed
    /// costs as much as 200 kg, and no saving of mass pays for a disconnected joint.
    fn default() -> Self {
        Self {
            compliance: 0.1,
            stress: 2_000.0,
            connectivity: 5_000.0,
        }
    }
}

/// The four terms of the objective for one design, before weighting.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Terms {
    /// Mass of all present members in kilograms.
    pub mass: f64,
    /// Work of the loads on the displacements they cause, in joules: twice the strain energy
    /// stored in the structure. Lower is stiffer.
    pub compliance: f64,
    /// Sum over all present members of `max(0, |stress| / allowable - 1)`.
    ///
    /// Zero when every member is within its allowable stress; 0.1 for one member that is
    /// 10 % over.
    pub overstress: f64,
    /// Number of connectivity defects, see [`defects`](crate::connectivity::defects).
    pub defects: u32,
}

impl Terms {
    /// Returns the energy of the design: `mass + compliance_weight × compliance +
    /// stress_penalty + connectivity_penalty`, in kilograms.
    #[must_use]
    pub fn energy(&self, weights: &Weights) -> f64 {
        self.mass
            + weights.compliance * self.compliance
            + weights.stress * self.overstress
            + weights.connectivity * f64::from(self.defects)
    }

    /// Returns `true` if the design is one connected structure within its allowable stresses.
    #[must_use]
    pub fn is_sound(&self) -> bool {
        self.defects == 0 && self.overstress <= 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The energy weights each term as documented.
    #[test]
    fn energy_is_the_weighted_sum() {
        let terms = Terms {
            mass: 1_000.0,
            compliance: 400.0,
            overstress: 0.5,
            defects: 2,
        };
        let weights = Weights {
            compliance: 0.5,
            stress: 100.0,
            connectivity: 10.0,
        };

        assert!((terms.energy(&weights) - 1_270.0).abs() < 1e-9);
        assert!(!terms.is_sound());
    }
}
