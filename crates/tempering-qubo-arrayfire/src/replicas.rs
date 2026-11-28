//! The assignments of a batch of replicas, laid out for a matrix product.

/// The assignments of `count` replicas of a model with `variables` variables.
///
/// The values are a column-major `variables × count` matrix of `0.0` and `1.0`: replica `r`
/// is the contiguous column `values[r * variables..(r + 1) * variables]`. That is the
/// layout ArrayFire copies to a device as it is, so a batch is uploaded without a
/// conversion pass.
///
/// # Examples
///
/// ```
/// use tempering_qubo_arrayfire::Replicas;
///
/// let mut replicas = Replicas::new(3, 2);
/// replicas.set(1, &[true, false, true]);
///
/// assert_eq!(replicas.replica(0), [0.0, 0.0, 0.0]);
/// assert_eq!(replicas.replica(1), [1.0, 0.0, 1.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Replicas {
    /// The number of variables per replica, the number of rows of the matrix.
    variables: usize,
    /// The number of replicas, the number of columns of the matrix.
    count: usize,
    /// The matrix in column-major order. Exactly `variables · count` entries, each `0.0` or
    /// `1.0`.
    values: Vec<f32>,
}

impl Replicas {
    /// Creates `count` replicas of `variables` variables, every variable cleared.
    ///
    /// # Panics
    ///
    /// Panics if `variables · count` overflows `usize`.
    #[must_use]
    pub fn new(variables: usize, count: usize) -> Self {
        let entries = variables
            .checked_mul(count)
            .expect("the batch size overflows usize");

        Self {
            variables,
            count,
            values: vec![0.0; entries],
        }
    }

    /// Creates one replica per assignment of `assignments`.
    ///
    /// # Panics
    ///
    /// Panics if an assignment does not have `variables` values.
    #[must_use]
    pub fn from_bits<'a>(
        variables: usize,
        assignments: impl IntoIterator<Item = &'a [bool]>,
    ) -> Self {
        let mut replicas = Self::new(variables, 0);

        for bits in assignments {
            replicas.push(bits);
        }

        replicas
    }

    /// Appends a replica with the assignment `bits`.
    ///
    /// # Panics
    ///
    /// Panics if `bits` does not have one value per variable.
    pub fn push(&mut self, bits: &[bool]) {
        assert_eq!(bits.len(), self.variables, "one value per variable");

        self.values
            .extend(bits.iter().map(|&bit| f32::from(u8::from(bit))));
        self.count += 1;
    }

    /// Replaces the assignment of replica `replica` with `bits`.
    ///
    /// # Panics
    ///
    /// Panics if `replica` is not below [`count`](Self::count) or `bits` does not have one
    /// value per variable.
    pub fn set(&mut self, replica: usize, bits: &[bool]) {
        assert_eq!(bits.len(), self.variables, "one value per variable");

        for (value, &bit) in self.column_mut(replica).iter_mut().zip(bits) {
            *value = f32::from(u8::from(bit));
        }
    }

    /// Returns the number of variables per replica.
    #[must_use]
    pub fn variables(&self) -> usize {
        self.variables
    }

    /// Returns the number of replicas.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Returns the values of replica `replica`, `0.0` or `1.0` per variable.
    ///
    /// # Panics
    ///
    /// Panics if `replica` is not below [`count`](Self::count).
    #[must_use]
    pub fn replica(&self, replica: usize) -> &[f32] {
        assert!(replica < self.count, "replica {replica} of {}", self.count);

        &self.values[replica * self.variables..(replica + 1) * self.variables]
    }

    /// Returns the whole column-major `variables × count` matrix.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Returns the values of replica `replica` for writing.
    fn column_mut(&mut self, replica: usize) -> &mut [f32] {
        assert!(replica < self.count, "replica {replica} of {}", self.count);

        &mut self.values[replica * self.variables..(replica + 1) * self.variables]
    }
}
