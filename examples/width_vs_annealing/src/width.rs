//! The town as a planning problem for width-based search.
//!
//! The search sees states, successors and features, nothing else. A state is the courier's
//! place and every package's location; the features are "the courier is at place `p`" and
//! "package `i` is at location `l`". Novelty over them prunes the state space, and the goal
//! count of best-first width search ([`width_search::bfws`]) steers towards deliveries.

use width_search::{GoalCount, SearchResult, WidthProblem, bfws, siw};

use crate::town::{Action, Location, Place, Town};

/// A search state.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct State {
    /// The courier's place.
    pub courier: Place,
    /// Each package's location, indexed like [`Town::packages`].
    pub locations: Vec<Location>,
}

/// Which width-based search to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Search {
    /// Best-first width search with novelty width `k` and the goal count.
    Bfws(usize),
    /// Serialized iterated width: one IW run per delivery, widths up to `k`.
    Siw(usize),
}

impl Search {
    /// Returns a short label such as `BFWS(1)`.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Bfws(width) => format!("BFWS({width})"),
            Self::Siw(width) => format!("SIW({width})"),
        }
    }
}

/// The outcome of a search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    /// The plan, if one was found.
    pub plan: Option<Vec<Action>>,
    /// Nodes whose successors were generated.
    pub expanded: usize,
    /// States generated.
    pub generated: usize,
}

/// Runs `search` on `town`.
#[must_use]
pub fn solve(town: &Town, search: Search) -> Outcome {
    let problem = Planning(town);
    let SearchResult {
        plan,
        expanded,
        generated,
    } = match search {
        Search::Bfws(width) => bfws(&problem, width),
        Search::Siw(width) => siw(&problem, width),
    };

    Outcome {
        plan,
        expanded,
        generated,
    }
}

/// The adapter that presents a [`Town`] as a [`WidthProblem`].
struct Planning<'a>(&'a Town);

impl Planning<'_> {
    /// Returns the feature id of `package` being at `location`.
    fn location_feature(&self, package: usize, location: Location) -> u32 {
        let places = self.0.places();
        let slot = match location {
            Location::At(place) => place,
            Location::Carried => places,
        };

        id(places + package * (places + 1) + slot)
    }

    /// Pushes the pick-ups possible in `state`, if the courier's hands are free.
    fn push_picks(&self, state: &State, out: &mut Vec<(Action, State)>) {
        if state.locations.contains(&Location::Carried) {
            return;
        }

        for (package, &location) in state.locations.iter().enumerate() {
            let waiting = location == Location::At(state.courier);
            let delivered = self.0.packages()[package].to == state.courier;

            if waiting && !delivered {
                let mut next = state.clone();
                next.locations[package] = Location::Carried;
                out.push((Action::Pick(package), next));
            }
        }
    }
}

impl WidthProblem for Planning<'_> {
    type State = State;
    type Action = Action;

    fn initial_state(&self) -> State {
        State {
            courier: 0,
            locations: self
                .0
                .packages()
                .iter()
                .map(|package| Location::At(package.from))
                .collect(),
        }
    }

    fn successors(&self, state: &State, out: &mut Vec<(Action, State)>) {
        for next in self.0.neighbors(state.courier) {
            out.push((
                Action::Ride(next),
                State {
                    courier: next,
                    ..state.clone()
                },
            ));
        }

        if let Some(package) = state.locations.iter().position(|&l| l == Location::Carried) {
            let mut next = state.clone();
            next.locations[package] = Location::At(state.courier);
            out.push((Action::Drop, next));
        }

        self.push_picks(state, out);
    }

    fn features(&self, state: &State, out: &mut Vec<u32>) {
        out.push(id(state.courier));

        for (package, &location) in state.locations.iter().enumerate() {
            out.push(self.location_feature(package, location));
        }
    }

    fn num_features(&self) -> usize {
        let places = self.0.places();

        places + self.0.packages().len() * (places + 1)
    }

    fn is_goal(&self, state: &State) -> bool {
        self.0.is_delivered(&state.locations)
    }
}

impl GoalCount for Planning<'_> {
    fn unsatisfied_goals(&self, state: &State) -> usize {
        state
            .locations
            .iter()
            .zip(self.0.packages())
            .filter(|&(&location, package)| location != Location::At(package.to))
            .count()
    }
}

/// Converts an index into a feature id.
fn id(index: usize) -> u32 {
    u32::try_from(index).expect("towns have fewer than 2^32 features")
}
