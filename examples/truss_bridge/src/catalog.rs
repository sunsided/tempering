//! The discrete choices for a member: absent, or one profile of a small catalog.

/// A material and cross-section a member can be built from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Profile {
    /// Short label for tables and legends.
    pub name: &'static str,
    /// Cross-section area in square meters.
    pub area: f64,
    /// Young's modulus in pascals.
    pub youngs_modulus: f64,
    /// Density in kilograms per cubic meter.
    pub density: f64,
    /// Largest axial stress, tension or compression, the profile may carry, in pascals.
    pub allowable_stress: f64,
}

impl Profile {
    /// Creates a structural steel profile with the given area in square meters.
    const fn steel(name: &'static str, area: f64) -> Self {
        Self {
            name,
            area,
            youngs_modulus: 210.0e9,
            density: 7850.0,
            allowable_stress: 160.0e6,
        }
    }

    /// Creates an aluminium alloy profile with the given area in square meters.
    const fn aluminium(name: &'static str, area: f64) -> Self {
        Self {
            name,
            area,
            youngs_modulus: 70.0e9,
            density: 2700.0,
            allowable_stress: 110.0e6,
        }
    }

    /// Axial rigidity `E A` in newtons: the force per unit of strain.
    #[must_use]
    pub const fn rigidity(&self) -> f64 {
        self.youngs_modulus * self.area
    }

    /// Mass per meter of member, in kilograms.
    #[must_use]
    pub const fn linear_density(&self) -> f64 {
        self.density * self.area
    }
}

/// The profiles a member can take, lightest first.
///
/// Steel and aluminium have nearly the same stiffness per mass, but aluminium carries about
/// twice the stress per mass, while only steel reaches the largest rigidity a single member
/// can have. Which one is right for a member depends on what limits it.
pub const CATALOG: [Profile; 6] = [
    Profile::aluminium("Al 10", 10.0e-4),
    Profile::aluminium("Al 20", 20.0e-4),
    Profile::aluminium("Al 40", 40.0e-4),
    Profile::steel("St 10", 10.0e-4),
    Profile::steel("St 20", 20.0e-4),
    Profile::steel("St 40", 40.0e-4),
];

/// Number of values a [`Section`] can take: absent plus every catalog profile.
pub const SECTIONS: u8 = 7;

const _: () = assert!(SECTIONS as usize == CATALOG.len() + 1);

/// What one candidate member is made of: nothing, or a profile of the [`CATALOG`].
///
/// This is the discrete variable the annealer changes. Setting it to
/// [`ABSENT`](Self::ABSENT) or back is a change of topology; switching between profiles
/// changes the material or the cross-section class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Section(u8);

impl Section {
    /// The member does not exist.
    pub const ABSENT: Self = Self(0);

    /// The heaviest and stiffest profile, the last one of the [`CATALOG`].
    pub const HEAVIEST: Self = Self(SECTIONS - 1);

    /// Creates a section from its code: 0 for absent, `k` for the profile `CATALOG[k - 1]`.
    ///
    /// Returns `None` if `code` is not below [`SECTIONS`].
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        if code < SECTIONS {
            Some(Self(code))
        } else {
            None
        }
    }

    /// Returns the code of the section, see [`from_code`](Self::from_code).
    #[must_use]
    pub const fn code(self) -> u8 {
        self.0
    }

    /// Returns `true` if the member exists.
    #[must_use]
    pub const fn is_present(self) -> bool {
        self.0 != 0
    }

    /// Returns the profile of the member, or `None` if it is absent.
    #[must_use]
    pub fn profile(self) -> Option<&'static Profile> {
        let index = usize::from(self.0).checked_sub(1)?;

        CATALOG.get(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Section codes convert both ways, and only codes below `SECTIONS` exist.
    #[test]
    fn codes_round_trip() {
        for code in 0..SECTIONS {
            let section = Section::from_code(code).unwrap();

            assert_eq!(section.code(), code);
            assert_eq!(section.is_present(), section.profile().is_some());
        }

        assert_eq!(Section::from_code(SECTIONS), None);
        assert_eq!(Section::ABSENT.profile(), None);
        assert_eq!(Section::HEAVIEST.profile().unwrap().name, "St 40");
    }

    /// Every profile has positive stiffness, density and strength.
    #[test]
    fn catalog_is_physical() {
        for profile in &CATALOG {
            assert!(profile.rigidity() > 0.0 && profile.linear_density() > 0.0);
            assert!(profile.allowable_stress > 0.0);
        }
    }
}
