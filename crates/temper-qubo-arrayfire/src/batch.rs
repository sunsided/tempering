//! The interface every backend implements: energies and fields of a batch of replicas.

use crate::Replicas;

/// Evaluates a whole batch of [`Replicas`] of one QUBO model at once.
///
/// With pair matrix `B` (symmetric, zero diagonal), linear terms `a`, offset `c` and the
/// replicas as the columns of `X`, a backend computes
///
/// - the local fields `H = B X + a 1ᵀ`, one column per replica: `Hᵢᵣ` is the energy gained by
///   setting variable `i` of replica `r`, so flipping it changes the energy by
///   `(1 − 2 Xᵢᵣ) Hᵢᵣ`;
/// - the energies `Eᵣ = c + Σᵢ Xᵢᵣ (aᵢ + ½ (B X)ᵢᵣ)`.
///
/// Results are `f32`, the type GPUs are fast at. For an integer model they are exact as
/// long as every partial sum stays below 2²⁴ in magnitude. The device sums twice the
/// energy before it halves it, so a model whose coefficients satisfy
/// `|c| + 2 (Σᵢ |aᵢ| + Σ_{i<j} |bᵢⱼ|) ≤ 2²⁴` is exact for every assignment; for the fields
/// alone, `|aᵢ| + Σⱼ |bᵢⱼ| ≤ 2²⁴` for every variable `i` is enough.
pub trait BatchEnergy {
    /// Returns the number of variables of the model.
    fn variables(&self) -> usize;

    /// Writes the energy of each replica into `energies`.
    ///
    /// # Panics
    ///
    /// Panics if the replicas do not have [`variables`](Self::variables) variables or
    /// `energies` does not have one entry per replica.
    fn energies(&mut self, replicas: &Replicas, energies: &mut [f32]);

    /// Writes the local fields of every variable of each replica into `fields`, column-major
    /// like the [`Replicas`], and the energy of each replica into `energies`.
    ///
    /// # Panics
    ///
    /// Panics if the replicas do not have [`variables`](Self::variables) variables,
    /// `fields` does not have one entry per variable and replica, or `energies` does not
    /// have one entry per replica.
    fn fields(&mut self, replicas: &Replicas, fields: &mut [f32], energies: &mut [f32]);
}

/// Panics unless `replicas` belong to a model of `variables` variables and `energies` has
/// one entry per replica.
pub(crate) fn check_energies(variables: usize, replicas: &Replicas, energies: &[f32]) {
    assert_eq!(
        replicas.variables(),
        variables,
        "the replicas must have the variables of the model"
    );
    assert_eq!(energies.len(), replicas.count(), "one energy per replica");
}

/// Panics unless the buffers of [`BatchEnergy::fields`] fit `replicas` and the model.
pub(crate) fn check_fields(
    variables: usize,
    replicas: &Replicas,
    fields: &[f32],
    energies: &[f32],
) {
    check_energies(variables, replicas, energies);
    assert_eq!(
        fields.len(),
        replicas.values().len(),
        "one field per variable and replica"
    );
}
