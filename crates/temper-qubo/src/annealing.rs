//! Simulated annealing as a `planning-qubo` sampler.

use planning_qubo::{Budget, Qubo, Run, Sample, Sampler};
use rand_core::Rng;
use temper_core::search::advance_under;
use temper_san::{Annealer, Symmetric, Work};

use crate::best::Best;
use crate::{Groups, Model, Moves, QuboState, SampleError, Settings, Tempered};

/// The annealer of a run over an owned model.
type Engine<T> = Annealer<QuboState<T>, <T as Tempered>::Cooling>;

/// Simulated annealing on the `temper-san` engine, as a [`Sampler`] for [`Qubo`] models.
///
/// Each [`Sampler::sample`] call starts from a uniform random assignment and runs the
/// sweeps of its [`Settings`], cooling geometrically from the hot to the cold temperature
/// with every proposal. It returns the lowest-energy assignment it visited.
///
/// The unit of work is one flip proposal. The work counters are a [`Work`]: every proposal
/// is one step, one evaluation and one work unit. Any `search-core` budget over a `Work`
/// stops the run, including a plain [`temper_san::Budget`] such as `Budget::Steps(500)`,
/// and a stopped run resumes at the same variable, temperature and random state. A run in
/// slices therefore gives the same result as one run without a budget.
///
/// With [`i64`] coefficients the whole run is integer arithmetic: energies are exact, and
/// with a portable generator such as those of [`temper_san::rng`] the sample is the same
/// on every target.
///
/// The sampler keeps its workspace between calls: a call on a model with as many
/// variables and pairs as the previous one allocates nothing.
///
/// # Examples
///
/// ```
/// use planning_qubo::{Sampler, Status, Unlimited, assignment};
/// use temper_qubo::{Annealing, Settings};
/// use temper_san::Budget;
/// use temper_san::rng::Xoshiro256PlusPlus;
///
/// // Three tasks for three agents, one task each. The penalty exceeds the sum of all costs.
/// let costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]];
/// let encoding = assignment::encode(&costs, &[1, 1, 1], 30)?;
/// let qubo = encoding.problem().qubo();
///
/// let rng = Xoshiro256PlusPlus::seed_from_u64(7);
/// let mut sampler = Annealing::new(rng, Settings::from_model(200));
///
/// // One frame: at most 90 flip proposals.
/// let run = sampler.sample(qubo, Budget::Steps(90))?;
/// assert_eq!((run.status, run.stats.steps), (Status::OutOfBudget, 90));
///
/// // Later frames, or as here: the rest in one go.
/// let run = sampler.resume(Unlimited)?;
/// let decoded = encoding.decode(run.sample.bits);
///
/// assert_eq!(run.status, Status::Finished);
/// assert_eq!(decoded.agents, [Some(1), Some(0), Some(2)]);
/// assert_eq!(decoded.cost, 5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Annealing<R, T: Tempered> {
    /// The random source for the initial assignment and the acceptance tests.
    rng: R,
    /// The length, the temperature range and the flip order of each run.
    settings: Settings,
    /// The current assignment, which owns the model copy of the run.
    state: QuboState<T>,
    /// The proposal, with the position of the current sweep.
    flips: Symmetric<Moves>,
    /// The exactly-one groups of the models this sampler is given; empty for flips only.
    groups: Groups,
    /// The engine of the current run; `None` until the first [`Sampler::sample`] call.
    engine: Option<Engine<T>>,
    /// The lowest-energy assignment of the current run.
    best: Best<T>,
}

impl<R: Rng, T: Tempered> Annealing<R, T> {
    /// Creates a sampler that draws from `rng` and follows `settings`.
    #[must_use]
    pub fn new(rng: R, settings: Settings) -> Self {
        Self {
            rng,
            settings,
            state: QuboState::new(Model::new()),
            flips: Symmetric(Moves::new(settings.order())),
            groups: Groups::new(),
            engine: None,
            best: Best::new(),
        }
    }

    /// Proposes group moves on the exactly-one `groups` of every model this sampler is
    /// given, in addition to single-bit flips. See [`Moves`] for the cycle of moves.
    ///
    /// The groups must fit every model passed to [`Sampler::sample`]; a variable outside
    /// the model fails the call with [`SampleError::Groups`].
    #[must_use]
    pub fn with_groups(mut self, groups: Groups) -> Self {
        self.groups = groups;
        self
    }

    /// Returns the exactly-one groups the sampler proposes group moves on.
    #[must_use]
    pub const fn groups(&self) -> &Groups {
        &self.groups
    }

    /// Returns the settings of the sampler.
    #[must_use]
    pub const fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Returns the outcome counters of the current run, or `None` before the first run.
    ///
    /// The counters are those of the engine: accepted, rejected and uphill proposals and
    /// new bests since the run started, over all calls.
    #[must_use]
    pub fn outcomes(&self) -> Option<&temper_san::Stats> {
        self.engine.as_ref().map(|engine| &engine.state().stats)
    }

    /// Resets the workspace for a new run on `qubo`, from a random assignment.
    fn start(&mut self, qubo: &Qubo<T>) -> Result<(), SampleError> {
        self.engine = None;
        let groups = &self.groups;
        self.state.with_model(|model| {
            model.rebuild(qubo);
            model.set_groups(groups)
        })?;
        self.state.randomize(&mut self.rng);
        self.flips.0.restart();

        let engine = self.engine_for_run()?;

        self.best.set(self.state.bits(), engine.state().energy);
        self.engine = Some(engine);

        Ok(())
    }

    /// Creates the engine for a run on the current model: the cooling schedule and the
    /// step limit.
    fn engine_for_run(&self) -> Result<Engine<T>, SampleError> {
        let model = self.state.model();
        let (hot, cold) = self
            .settings
            .temperatures()
            .unwrap_or_else(|| model.temperature_range());
        let steps = total_steps(self.settings.sweeps(), self.state.bits().len());

        // The last proposal has index `steps - 1` and is decided at the cold temperature.
        let cooling = T::cooling(
            T::temperature(hot)?,
            T::temperature(cold)?,
            steps.saturating_sub(1).max(1),
        )?;

        Ok(Annealer::new(cooling, &self.state)?.with_step_limit(steps))
    }

    /// Runs the remaining proposals until the run finishes or `budget` is exhausted.
    fn run<B: Budget<Work>>(&mut self, budget: B) -> Result<Run<Sample<'_, T>, Work>, SampleError> {
        let Self {
            rng,
            state,
            flips,
            engine,
            best,
            ..
        } = self;
        let engine = engine.as_mut().ok_or(SampleError::NothingToResume)?;

        let progress = advance_under(budget, temper_san::Budget::Steps(1), |unit| {
            let progress = engine.advance(state, flips, rng, unit)?;
            best.improve(state.bits(), engine.state().energy);

            Ok::<_, SampleError>(progress)
        })?;

        Ok(Run {
            sample: best.sample(state.model()),
            status: progress.stop.into(),
            stats: progress.spent,
        })
    }
}

/// Returns the number of proposals of a run: one per variable and sweep.
pub(crate) fn total_steps(sweeps: u32, variables: usize) -> u64 {
    u64::from(sweeps).saturating_mul(u64::try_from(variables).unwrap_or(u64::MAX))
}

impl<R: Rng, T: Tempered> Sampler<Qubo<T>> for Annealing<R, T> {
    type Stats = Work;
    type Sample<'a>
        = Sample<'a, T>
    where
        Self: 'a;
    type Error = SampleError;

    /// Starts a new run on `model`, and runs until it finishes or `budget` is exhausted.
    ///
    /// # Errors
    ///
    /// Returns [`SampleError::Engine`] if the temperature range of the run or an energy of
    /// the model is not representable, see there, and [`SampleError::Groups`] if the
    /// groups of the sampler do not fit the model.
    fn sample<B: Budget<Work>>(
        &mut self,
        model: &Qubo<T>,
        budget: B,
    ) -> Result<Run<Sample<'_, T>, Work>, SampleError> {
        self.start(model)?;

        self.run(budget)
    }

    /// Continues the current run until it finishes or `budget` is exhausted.
    ///
    /// # Errors
    ///
    /// Returns [`SampleError::NothingToResume`] if no run exists yet, and
    /// [`SampleError::Engine`] as [`sample`](Self::sample) does.
    fn resume<B: Budget<Work>>(
        &mut self,
        budget: B,
    ) -> Result<Run<Sample<'_, T>, Work>, SampleError> {
        self.run(budget)
    }
}
