//! Parallel tempering as a `planning-qubo` sampler.

use alloc::sync::Arc;
use core::num::NonZeroU32;

use crate::rng::Xoshiro256PlusPlus;
use crate::{ParallelTempering, SwapStats, Symmetric, Work};
use planning_qubo::{Budget, Qubo, Run, Sample, Sampler};
use rand_core::Rng;
use tempering_core::search::advance_under;

use crate::qubo::best::Best;
use crate::qubo::{Groups, Model, Moves, QuboState, SampleError, Settings, Tempered};

/// A replica: an assignment that shares the model of the run.
type Replica<T> = QuboState<T, Arc<Model<T>>>;

/// The parallel-tempering run over `N` replicas.
type Engine<T, const N: usize> = ParallelTempering<Replica<T>, N>;

/// Parallel tempering on the `tempering` engine, as a [`Sampler`] for [`Qubo`] models.
///
/// `N` replicas of the assignment sit on a geometric ladder of fixed temperatures between
/// the cold and the hot temperature of the [`Settings`]. In every round each replica does
/// one sweep at the temperature of its rung, then neighboring rungs may exchange their
/// assignments. The hot replicas cross the penalty barriers of an encoded problem, and
/// what they find travels down to the cold rung. Each [`Sampler::sample`] call starts all
/// replicas from random assignments, runs `sweeps` rounds and returns the lowest-energy
/// assignment any replica visited.
///
/// The unit of work is one flip proposal of one replica; a run has `N · sweeps · variables`
/// of them. Budgets, statistics, resumption and reproducibility are those of
/// [`Annealing`](crate::qubo::Annealing): the counters are a [`Work`], any `search-core` budget
/// over it stops the run, and a run in slices gives the same result as one run.
///
/// Every rung draws from its own generator and the exchanges from one more, so that what
/// a rung does never depends on the random numbers another rung consumed.
///
/// The replicas share one copy of the model. The sampler keeps its workspace between
/// calls: a call on a model with as many variables and pairs as the previous one allocates
/// nothing.
///
/// The type needs atomic reference counts and is therefore missing on targets without
/// them, such as `thumbv6m-none-eabi`.
///
/// # Examples
///
/// ```
/// use planning_qubo::{Sampler, Status, Unlimited, assignment};
/// use tempering::qubo::{Settings, Tempering};
///
/// let costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]];
/// let encoding = assignment::encode(&costs, &[1, 1, 1], 30)?;
///
/// let mut sampler = Tempering::<_, i64, 4>::seeded(7, Settings::from_model(50));
/// let run = sampler.sample(encoding.problem().qubo(), Unlimited)?;
/// let decoded = encoding.decode(run.sample.bits);
///
/// assert_eq!(run.status, Status::Finished);
/// assert_eq!(run.stats.steps, 4 * 50 * 9);
/// assert_eq!((decoded.cost, decoded.is_feasible()), (5, true));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Tempering<R, T: Tempered, const N: usize> {
    /// The random source of each rung, for its initial assignment and acceptance tests.
    rngs: [R; N],
    /// The random source of the exchanges.
    swap_rng: R,
    /// The length, the ladder range and the flip order of each run.
    settings: Settings,
    /// The model of the current run, shared with every replica.
    model: Arc<Model<T>>,
    /// The buffers of the previous model. Not shared between calls, so the next run can
    /// rebuild in place.
    spare: Arc<Model<T>>,
    /// The assignment of each replica.
    replicas: [Replica<T>; N],
    /// The proposal of each rung, with the position of its current sweep.
    flips: [Symmetric<Moves>; N],
    /// The exactly-one groups of the models this sampler is given; empty for flips only.
    groups: Groups,
    /// The engine of the current run; `None` until the first [`Sampler::sample`] call.
    engine: Option<Engine<T, N>>,
    /// The lowest-energy assignment of the current run.
    best: Best<T>,
}

impl<T: Tempered, const N: usize> Tempering<Xoshiro256PlusPlus, T, N> {
    /// Creates a sampler whose `N + 1` generators are non-overlapping streams of one seed.
    #[must_use]
    pub fn seeded(seed: u64, settings: Settings) -> Self {
        let mut root = Xoshiro256PlusPlus::seed_from_u64(seed);
        let rngs = root.clone().streams::<N>();

        for _ in 0..N {
            root.jump();
        }

        Self::new(rngs, root, settings)
    }
}

impl<R: Rng, T: Tempered, const N: usize> Tempering<R, T, N> {
    /// Creates a sampler that follows `settings`.
    ///
    /// Rung `r` draws from `rngs[r]` and the exchanges from `swap_rng`. Give every one of
    /// them a stream of its own.
    #[must_use]
    pub fn new(rngs: [R; N], swap_rng: R, settings: Settings) -> Self {
        let model = Arc::new(Model::new());

        Self {
            rngs,
            swap_rng,
            settings,
            replicas: core::array::from_fn(|_| QuboState::new(Arc::clone(&model))),
            model,
            spare: Arc::new(Model::new()),
            flips: [Symmetric(Moves::new(settings.order())); N],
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

    /// Returns the exchange counters of the rungs `lower` and `lower + 1` in the current
    /// run, or `None` before the first run.
    ///
    /// An acceptance rate far below about 20 % means the two temperatures are too far
    /// apart: use more replicas or a narrower range.
    ///
    /// # Panics
    ///
    /// Panics if `lower + 1` is not below `N`.
    #[must_use]
    pub fn exchanges(&self, lower: usize) -> Option<SwapStats> {
        self.engine.as_ref().map(|engine| engine.swap_stats(lower))
    }

    /// Resets the workspace for a new run on `qubo`, from random assignments.
    fn start(&mut self, qubo: &Qubo<T>) -> Result<(), SampleError> {
        self.engine = None;
        self.load(qubo)?;

        for ((replica, rng), flips) in self
            .replicas
            .iter_mut()
            .zip(&mut self.rngs)
            .zip(&mut self.flips)
        {
            replica.randomize(rng);
            flips.0.restart();
        }

        let engine = self.engine_for_run()?;

        self.best.set(self.replicas[0].bits(), engine.energy(0));
        note_best(&engine, &self.replicas, &mut self.best);
        self.engine = Some(engine);

        Ok(())
    }

    /// Builds `qubo` into the spare buffers and hands the result to every replica.
    ///
    /// The replicas then hold the only other references to the new model, and the model
    /// of the previous run becomes the spare.
    fn load(&mut self, qubo: &Qubo<T>) -> Result<(), SampleError> {
        let spare = Arc::make_mut(&mut self.spare);
        spare.rebuild(qubo);
        spare.set_groups(&self.groups)?;
        core::mem::swap(&mut self.model, &mut self.spare);

        for replica in &mut self.replicas {
            drop(replica.rebind(Arc::clone(&self.model)));
        }

        Ok(())
    }

    /// Creates the engine for a run on the current model: the ladder, one sweep per rung
    /// and round, and the round limit.
    fn engine_for_run(&self) -> Result<Engine<T, N>, SampleError> {
        let (hot, cold) = self
            .settings
            .temperatures()
            .unwrap_or_else(|| self.model.ladder_range());
        let ladder = T::ladder(T::temperature(cold)?, T::temperature(hot)?)?;

        let variables = u32::try_from(self.model.len()).unwrap_or(u32::MAX);
        let sweep = NonZeroU32::new(variables).unwrap_or(NonZeroU32::MIN);
        let rounds = if variables == 0 {
            0
        } else {
            self.settings.sweeps()
        };

        let engine = ParallelTempering::new(ladder, sweep, &self.replicas)?;

        Ok(engine.with_round_limit(u64::from(rounds)))
    }

    /// Runs the remaining proposals until the run finishes or `budget` is exhausted.
    fn run<B: Budget<Work>>(&mut self, budget: B) -> Result<Run<Sample<'_, T>, Work>, SampleError> {
        let Self {
            rngs,
            swap_rng,
            model,
            replicas,
            flips,
            engine,
            best,
            ..
        } = self;
        let engine = engine.as_mut().ok_or(SampleError::NothingToResume)?;

        let progress = advance_under(budget, crate::Budget::Steps(1), |unit| {
            let progress = engine.advance(replicas, flips, rngs, swap_rng, unit)?;
            note_best(engine, replicas, best);

            Ok::<_, SampleError>(progress)
        })?;

        Ok(Run {
            sample: best.sample(model),
            status: progress.stop.into(),
            stats: progress.spent,
        })
    }
}

/// Records the assignment of any rung whose energy is below the best so far.
fn note_best<T: Tempered, const N: usize>(
    engine: &Engine<T, N>,
    replicas: &[Replica<T>; N],
    best: &mut Best<T>,
) {
    for rung in 0..N {
        best.improve(
            replicas[engine.replica_at(rung)].bits(),
            engine.energy(rung),
        );
    }
}

impl<R: Rng, T: Tempered, const N: usize> Sampler<Qubo<T>> for Tempering<R, T, N> {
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
    /// Returns [`SampleError::Engine`] if `N` is zero, or if the temperature range of the
    /// run or an energy of the model is not representable, see there, and
    /// [`SampleError::Groups`] if the groups of the sampler do not fit the model.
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
