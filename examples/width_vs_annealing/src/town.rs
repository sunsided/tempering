//! The shared problem: a courier who delivers packages across a grid town.
//!
//! The town is a `side × side` grid of places, connected to their four neighbors. Each
//! package waits at a pick-up place and has an address. The courier starts at the depot,
//! place zero, and carries one package at a time. A plan is a sequence of [`Action`]s, and
//! its cost is the number of rides. [`Town::execute`] checks a plan and prices it; both
//! solvers are judged by it.

/// A place, by index `row * side + column`.
pub type Place = usize;

/// One step of a plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    /// Ride to a neighboring place.
    Ride(Place),
    /// Pick up the package with this index, which must wait at the courier's place.
    Pick(usize),
    /// Hand over the carried package at the courier's place.
    Drop,
}

/// Where a package is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Location {
    /// At a place.
    At(Place),
    /// On the courier's bike.
    Carried,
}

/// A package: where it waits and where it goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Package {
    /// The pick-up place.
    pub from: Place,
    /// The address.
    pub to: Place,
}

/// Why a plan is not valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError {
    /// The action at this index cannot be executed in the state the plan reached.
    Illegal(usize),
    /// The plan ends before every package is delivered.
    Incomplete,
}

/// The town, its packages and the distance between every two places.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Town {
    /// Places per side of the grid.
    side: usize,
    /// The packages, in a fixed order.
    packages: Vec<Package>,
    /// Number of rides between two places, `distance[a * places + b]`.
    distance: Vec<u32>,
}

impl Town {
    /// Creates a town of `side × side` places with the given packages.
    ///
    /// # Panics
    ///
    /// Panics if `side` is zero or a package refers to a place outside the grid.
    #[must_use]
    pub fn new(side: usize, packages: Vec<Package>) -> Self {
        let places = side * side;

        assert!(side > 0, "a town has at least one place");
        assert!(
            packages.iter().all(|p| p.from < places && p.to < places),
            "packages stay inside the town"
        );

        let distance = (0..places)
            .flat_map(|a| (0..places).map(move |b| (a, b)))
            .map(|(a, b)| {
                let (ra, ca, rb, cb) = (a / side, a % side, b / side, b % side);
                u32::try_from(ra.abs_diff(rb) + ca.abs_diff(cb)).expect("small towns")
            })
            .collect();

        Self {
            side,
            packages,
            distance,
        }
    }

    /// The town of the example: a 7 × 7 grid with ten packages spread over it.
    #[must_use]
    pub fn example() -> Self {
        let routes = [
            (8, 40),
            (46, 2),
            (15, 33),
            (30, 6),
            (24, 48),
            (42, 10),
            (3, 45),
            (37, 19),
            (12, 28),
            (20, 0),
        ];

        Self::new(
            7,
            routes
                .into_iter()
                .map(|(from, to)| Package { from, to })
                .collect(),
        )
    }

    /// Returns the packages.
    #[must_use]
    pub fn packages(&self) -> &[Package] {
        &self.packages
    }

    /// Returns the number of places.
    #[must_use]
    pub const fn places(&self) -> usize {
        self.side * self.side
    }

    /// Returns the number of rides between two places.
    #[must_use]
    pub fn distance(&self, a: Place, b: Place) -> u32 {
        self.distance[a * self.places() + b]
    }

    /// Returns the neighbors of `place`.
    pub fn neighbors(&self, place: Place) -> impl Iterator<Item = Place> + '_ {
        let (row, column) = (place / self.side, place % self.side);
        let up = row.checked_sub(1).map(|r| r * self.side + column);
        let down = (row + 1 < self.side).then(|| place + self.side);
        let left = column.checked_sub(1).map(|_| place - 1);
        let right = (column + 1 < self.side).then(|| place + 1);

        [up, down, left, right].into_iter().flatten()
    }

    /// Returns the rides along a shortest path from `from` to `to`: columns first, then rows.
    #[must_use]
    pub fn path(&self, from: Place, to: Place) -> Vec<Action> {
        let (mut row, mut column) = (from / self.side, from % self.side);
        let (target_row, target_column) = (to / self.side, to % self.side);
        let mut rides = Vec::new();

        while column != target_column {
            column = if column < target_column {
                column + 1
            } else {
                column - 1
            };
            rides.push(Action::Ride(row * self.side + column));
        }

        while row != target_row {
            row = if row < target_row { row + 1 } else { row - 1 };
            rides.push(Action::Ride(row * self.side + column));
        }

        rides
    }

    /// Executes `plan` from the depot and returns its cost, the number of rides.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::Illegal`] with the index of the first action that cannot be
    /// executed, and [`PlanError::Incomplete`] if packages are left undelivered.
    pub fn execute(&self, plan: &[Action]) -> Result<u32, PlanError> {
        let mut courier = 0;
        let mut locations: Vec<Location> =
            self.packages.iter().map(|p| Location::At(p.from)).collect();
        let mut rides = 0;

        for (index, &action) in plan.iter().enumerate() {
            let legal = match action {
                Action::Ride(next) => {
                    let adjacent = self.neighbors(courier).any(|place| place == next);
                    courier = next;
                    rides += 1;
                    adjacent
                }
                Action::Pick(package) => {
                    let free = !locations.contains(&Location::Carried);
                    let here = locations.get(package) == Some(&Location::At(courier));
                    let legal = free && here && courier != self.packages[package].to;

                    if legal {
                        locations[package] = Location::Carried;
                    }

                    legal
                }
                Action::Drop => match locations.iter().position(|&l| l == Location::Carried) {
                    Some(package) => {
                        locations[package] = Location::At(courier);
                        true
                    }
                    None => false,
                },
            };

            if !legal {
                return Err(PlanError::Illegal(index));
            }
        }

        if self.is_delivered(&locations) {
            Ok(rides)
        } else {
            Err(PlanError::Incomplete)
        }
    }

    /// Returns `true` if every package is at its address.
    #[must_use]
    pub fn is_delivered(&self, locations: &[Location]) -> bool {
        locations
            .iter()
            .zip(&self.packages)
            .all(|(&location, package)| location == Location::At(package.to))
    }

    /// Returns the delivery order of a valid plan: the packages in the order they are picked
    /// up for the last time.
    #[must_use]
    pub fn delivery_order(&self, plan: &[Action]) -> Vec<usize> {
        let mut order: Vec<usize> = Vec::new();

        for action in plan {
            if let Action::Pick(package) = *action {
                order.retain(|&p| p != package);
                order.push(package);
            }
        }

        order
    }

    /// Returns the fewest rides of any plan, by dynamic programming over delivery orders.
    ///
    /// Carrying one package at a time, a plan is a delivery order plus the rides in between,
    /// and shortest rides are optimal for a fixed order. So the optimum is the cheapest
    /// order, found over subsets of delivered packages (Held and Karp) in
    /// `O(2^n · n^2)` steps; fine for the dozen packages of an example.
    ///
    /// # Panics
    ///
    /// Panics with more than 20 packages, where the table would not fit.
    #[must_use]
    pub fn optimum(&self) -> u32 {
        let count = self.packages.len();

        assert!(count <= 20, "the exact optimum is for small towns only");

        let full = (1_usize << count) - 1;
        let leg = |start: Place, package: &Package| {
            self.distance(start, package.from) + self.distance(package.from, package.to)
        };
        // cost[set * count + last]: fewest rides delivering `set`, ending with `last`.
        let mut cost = vec![u32::MAX; (full + 1) * count];

        for (last, package) in self.packages.iter().enumerate() {
            cost[(1 << last) * count + last] = leg(0, package);
        }

        for set in 1..=full {
            for last in (0..count).filter(|&last| set & (1 << last) != 0) {
                let so_far = cost[set * count + last];

                if so_far == u32::MAX {
                    continue;
                }

                for (next, package) in self.packages.iter().enumerate() {
                    if set & (1 << next) == 0 {
                        let entry = &mut cost[(set | 1 << next) * count + next];
                        *entry = (*entry).min(so_far + leg(self.packages[last].to, package));
                    }
                }
            }
        }

        (0..count)
            .map(|last| cost[full * count + last])
            .min()
            .unwrap_or(0)
    }

    /// Returns the plan that delivers the packages in `order`, riding shortest paths.
    #[must_use]
    pub fn plan_for_order(&self, order: &[usize]) -> Vec<Action> {
        let mut plan = Vec::new();
        let mut courier = 0;

        for &package in order {
            let Package { from, to } = self.packages[package];

            plan.extend(self.path(courier, from));
            plan.push(Action::Pick(package));
            plan.extend(self.path(from, to));
            plan.push(Action::Drop);
            courier = to;
        }

        plan
    }
}
