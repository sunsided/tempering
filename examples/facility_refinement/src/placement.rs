//! The state: which depot serves which customer, and where the depots stand.

use tempering::{Evaluation, ReversibleProblem, Snapshot};
use tempering_core::gradient::{Differentiable, HessianVector, Parameterized};

use crate::sites::Customer;
use crate::{CUSTOMERS, DEPOTS, SMOOTHING};

/// A change to a [`Placement`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Move {
    /// Serve `customer` from depot `to` instead of its current one.
    Reassign {
        /// Index of the customer.
        customer: usize,
        /// Index of the new depot. Never the current one.
        to: usize,
    },
    /// Move depot `depot` by `offset` kilometres. The proposal keeps it on the map.
    Shift {
        /// Index of the depot.
        depot: usize,
        /// Displacement, in kilometres.
        offset: [f64; 2],
    },
}

/// What [`ReversibleProblem::apply`] remembers to revert a [`Move`] exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Undo {
    /// Serve `customer` from `from` again.
    Reassign {
        /// Index of the customer.
        customer: usize,
        /// The depot it was served from.
        from: usize,
    },
    /// Put depot `depot` back at `position`.
    Shift {
        /// Index of the depot.
        depot: usize,
        /// Where it stood before.
        position: [f64; 2],
    },
}

/// Everything [`Snapshot`] saves: the assignment and the depot positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    /// The depot serving each customer.
    pub assignment: [usize; CUSTOMERS],
    /// Depot positions, in kilometres.
    pub depots: [[f64; 2]; DEPOTS],
}

/// Customers, the depot serving each, and the depot positions.
///
/// The cost is `sum demand * sqrt(|customer - depot|^2 + SMOOTHING^2)` over all customers,
/// in delivery-kilometres per week.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// The customers. Fixed.
    customers: [Customer; CUSTOMERS],
    /// The current layout.
    layout: Layout,
}

/// The smoothed distance between two points.
fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];

    // `tempering_core::gradient`'s float trait, so the example stays `no_std` without a `libm`
    // dependency of its own.
    tempering_core::gradient::Float::sqrt(dx * dx + dy * dy + SMOOTHING * SMOOTHING)
}

impl Placement {
    /// A placement with every customer served by depot `index % DEPOTS` and the depots at
    /// `depots`.
    #[must_use]
    pub fn new(customers: [Customer; CUSTOMERS], depots: [[f64; 2]; DEPOTS]) -> Self {
        Self {
            customers,
            layout: Layout {
                assignment: core::array::from_fn(|index| index % DEPOTS),
                depots,
            },
        }
    }

    /// The current layout.
    #[must_use]
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The customers.
    #[must_use]
    pub const fn customers(&self) -> &[Customer; CUSTOMERS] {
        &self.customers
    }

    /// The cost of serving `customer` from depot position `depot`.
    fn cost(&self, customer: usize, depot: [f64; 2]) -> f64 {
        let served = &self.customers[customer];

        served.demand * distance(served.position, depot)
    }

    /// The total cost with depot positions `depots`, everything else as it is.
    fn cost_with(&self, depots: &[[f64; 2]; DEPOTS]) -> f64 {
        (0..CUSTOMERS)
            .map(|customer| self.cost(customer, depots[self.layout.assignment[customer]]))
            .sum()
    }

    /// Returns the cost change of moving depot `depot` by `offset`, and the number of
    /// customers it serves, which is the work that took.
    fn shift_delta(&self, depot: usize, offset: [f64; 2]) -> (f64, u64) {
        let from = self.layout.depots[depot];
        let to = [from[0] + offset[0], from[1] + offset[1]];
        let mut delta = 0.0;
        let mut served = 0;

        for customer in 0..CUSTOMERS {
            if self.layout.assignment[customer] == depot {
                delta += self.cost(customer, to) - self.cost(customer, from);
                served += 1;
            }
        }

        (delta, served)
    }

    /// Serves every customer from the depot nearest to it and returns how many changed.
    ///
    /// With the positions fixed this is the best assignment, so alternating it with a
    /// refinement of the positions never raises the cost.
    pub fn assign_nearest(&mut self) -> usize {
        let mut changed = 0;

        for customer in 0..CUSTOMERS {
            let nearest = self.nearest_depot(customer);

            if nearest != self.layout.assignment[customer] {
                self.layout.assignment[customer] = nearest;
                changed += 1;
            }
        }

        changed
    }

    /// The depot closest to `customer`; the lowest index among equally close ones.
    fn nearest_depot(&self, customer: usize) -> usize {
        let mut best = 0;
        let mut best_cost = self.cost(customer, self.layout.depots[0]);

        for depot in 1..DEPOTS {
            let cost = self.cost(customer, self.layout.depots[depot]);

            if cost < best_cost {
                best = depot;
                best_cost = cost;
            }
        }

        best
    }

    /// Reads the depot positions out of a flat parameter vector.
    fn depots_from(x: &[f64]) -> [[f64; 2]; DEPOTS] {
        core::array::from_fn(|depot| [x[2 * depot], x[2 * depot + 1]])
    }
}

impl ReversibleProblem for Placement {
    type Move = Move;
    type Undo = Undo;
    type Energy = f64;

    fn energy(&self) -> f64 {
        self.cost_with(&self.layout.depots)
    }

    fn evaluate(&self, mv: &Move) -> Evaluation<f64> {
        match *mv {
            Move::Reassign { customer, to } => {
                let from = self.layout.assignment[customer];
                let delta = self.cost(customer, self.layout.depots[to])
                    - self.cost(customer, self.layout.depots[from]);

                Evaluation::with_work(delta, 2)
            }
            Move::Shift { depot, offset } => {
                let (delta, served) = self.shift_delta(depot, offset);

                Evaluation::with_work(delta, served)
            }
        }
    }

    fn apply(&mut self, mv: &Move, _delta: f64) -> Undo {
        match *mv {
            Move::Reassign { customer, to } => {
                let from = core::mem::replace(&mut self.layout.assignment[customer], to);

                Undo::Reassign { customer, from }
            }
            Move::Shift { depot, offset } => {
                let position = self.layout.depots[depot];
                self.layout.depots[depot] = [position[0] + offset[0], position[1] + offset[1]];

                Undo::Shift { depot, position }
            }
        }
    }

    fn undo(&mut self, undo: Undo) {
        match undo {
            Undo::Reassign { customer, from } => self.layout.assignment[customer] = from,
            Undo::Shift { depot, position } => self.layout.depots[depot] = position,
        }
    }
}

impl Snapshot for Placement {
    type Snapshot = Layout;

    fn snapshot_into(&self, out: &mut Layout) {
        *out = self.layout;
    }

    fn restore_from(&mut self, snapshot: &Layout) {
        self.layout = *snapshot;
    }
}

/// The cost as a function of the depot positions `x = (x0, y0, x1, y1, ...)`, with the
/// assignment held fixed.
impl Differentiable<f64> for Placement {
    fn dim(&self) -> usize {
        2 * DEPOTS
    }

    fn value(&self, x: &[f64], _scratch: &mut [f64]) -> f64 {
        self.cost_with(&Self::depots_from(x))
    }

    /// `d/d depot of demand * r` is `demand * (depot - customer) / r`.
    fn gradient(&self, x: &[f64], gradient: &mut [f64], scratch: &mut [f64]) -> f64 {
        let depots = Self::depots_from(x);
        gradient.fill(0.0);

        for (customer, served) in self.customers.iter().enumerate() {
            let depot = self.layout.assignment[customer];
            let position = depots[depot];
            let factor = served.demand / distance(served.position, position);

            gradient[2 * depot] += factor * (position[0] - served.position[0]);
            gradient[2 * depot + 1] += factor * (position[1] - served.position[1]);
        }

        self.value(x, scratch)
    }
}

/// The Hessian of `demand * r` with respect to its depot is
/// `demand * (I / r - d d^T / r^3)` for the offset `d = depot - customer`.
impl HessianVector<f64> for Placement {
    fn hessian_vector(&self, x: &[f64], direction: &[f64], out: &mut [f64], _scratch: &mut [f64]) {
        let depots = Self::depots_from(x);
        out.fill(0.0);

        for (customer, served) in self.customers.iter().enumerate() {
            let depot = self.layout.assignment[customer];
            let position = depots[depot];
            let r = distance(served.position, position);
            let d = [
                position[0] - served.position[0],
                position[1] - served.position[1],
            ];
            let v = [direction[2 * depot], direction[2 * depot + 1]];
            let along = (d[0] * v[0] + d[1] * v[1]) / (r * r * r);

            out[2 * depot] += served.demand * (v[0] / r - along * d[0]);
            out[2 * depot + 1] += served.demand * (v[1] / r - along * d[1]);
        }
    }
}

impl Parameterized<f64> for Placement {
    fn read_parameters(&self, out: &mut [f64]) {
        for (pair, depot) in out.chunks_exact_mut(2).zip(&self.layout.depots) {
            pair.copy_from_slice(depot);
        }
    }

    fn write_parameters(&mut self, x: &[f64]) {
        self.layout.depots = Self::depots_from(x);
    }
}
