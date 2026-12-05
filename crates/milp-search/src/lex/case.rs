//! Single-problem case coordinating pre-search, sequential portfolio members, and polish passes.

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold, start};

use crate::ledger::{self, kept};
use crate::lex::{self, polished, post, pre_search, suite};
use crate::member::{
    self, blocks, coverdrop, first_point, guided_repair, improve, neighbourhood, opendrop, polish,
    rescue, seed, steered,
};
use crate::portfolio::{self, run};
use crate::portfolio::{method, schedule};
use crate::state;

/// Post-member heuristic and polish passes supplied when constructing a [`Case`].
pub struct CasePasses<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    /// Rescue and rival construction pass.
    pub seed: seed::Seed<'p, A>,
    /// Incumbent and rival single-column improvement pass.
    pub improve: improve::Improve<'p, A>,
    /// Open-and-close cover-drop pass.
    pub coverdrop: coverdrop::CoverDrop<'p, A>,
    /// Optional steered constructions pass.
    pub steered: Option<steered::Steered<'p, A>>,
    /// Optional trailing open-drop pass.
    pub opendrop: Option<opendrop::OpenDrop<'p, A>>,
    /// Optional neighbourhood search pass.
    pub neighbourhood: Option<Box<dyn neighbourhood::Polish<kept::Kept<D>> + 'p>>,
    /// Steering-point preference order for polish passes.
    pub order: Vec<member::SteerKind>,
    /// Polish pass switches, reading limits, order, and allowance draw settings.
    pub settings: polish::Settings,
}

/// One problem alternative executed by a lexicographic session.
///
/// Owns the shared [`state::MipState`], dedicated pre-search pass, ordered portfolio members,
/// post-member polish suite, budget weight, level-opening marks, refusal cell, and first-point
/// stages.
pub struct Case<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    state: state::MipState<kept::Kept<D>>,
    pipeline: CasePipeline<'p, A, D>,
    opening: CaseOpening,
    #[cfg(feature = "testing")]
    tap: Option<Box<dyn lex::Tap<D> + 'p>>,
}

impl<'p, A, D> Case<'p, A, D>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: ledger::Hook<Witness = A::Witness>,
{
    /// Constructs a case from its shared state, ordered members, polish passes, budget weight,
    /// and first-point stages.
    ///
    /// Weights below `1` are clamped to `1`.
    pub fn new(
        state: state::MipState<kept::Kept<D>>,
        methods: Vec<Box<dyn member::Member<kept::Kept<D>> + 'p>>,
        passes: CasePasses<'p, A, D>,
        weight: u64,
        first: first_point::FirstPoint<'p, A, D>,
    ) -> Case<'p, A, D> {
        let opened = state.spent();
        let inherited = state.value();
        let suite = suite::Suite::new(
            suite::SuitePasses {
                seed: passes.seed,
                improve: passes.improve,
                coverdrop: passes.coverdrop,
                steered: passes.steered,
                guided_repair: None,
                opendrop: passes.opendrop,
                neighbourhood: passes.neighbourhood,
                rescue: None,
            },
            suite::SuiteConfig {
                order: passes.order,
                passes: passes.settings,
            },
        );

        Case {
            state,
            pipeline: CasePipeline {
                pre_search: pre_search::PreSearch::new(None),
                methods,
                suite,
                first,
            },
            opening: CaseOpening {
                weight: weight.max(1),
                opened,
                inherited,
            },
            #[cfg(feature = "testing")]
            tap: None,
        }
    }

    pub(crate) fn with_pre_search(
        self,
        pre_search: Option<blocks::Blocks<'p, A>>,
    ) -> Case<'p, A, D> {
        Case {
            pipeline: CasePipeline {
                pre_search: pre_search::PreSearch::new(pre_search),
                ..self.pipeline
            },
            ..self
        }
    }

    pub(crate) fn with_post_polish(self, runner: Option<post::Runner<'p, A>>) -> Case<'p, A, D> {
        Case {
            pipeline: CasePipeline {
                suite: self.pipeline.suite.with_post_polish(runner),
                ..self.pipeline
            },
            ..self
        }
    }

    pub(crate) fn with_guided_repair(
        self,
        guided_repair: Option<guided_repair::GuidedRepair<'p, A>>,
    ) -> Case<'p, A, D> {
        Case {
            pipeline: CasePipeline {
                suite: self.pipeline.suite.with_guided_repair(guided_repair),
                ..self.pipeline
            },
            ..self
        }
    }

    pub(crate) fn with_rescue(
        self,
        rescue: Option<Box<dyn rescue::Polish<D> + 'p>>,
    ) -> Case<'p, A, D> {
        Case {
            pipeline: CasePipeline {
                suite: self.pipeline.suite.with_rescue(rescue),
                ..self.pipeline
            },
            ..self
        }
    }

    pub(crate) fn has_post_polish(&self) -> bool {
        self.pipeline.suite.has_post_polish()
    }

    pub(crate) fn post_polish(
        &mut self,
        first_open: usize,
        open_rules: &[(level::Id, level::Rule)],
        budget: work::Units,
    ) -> Result<Option<Vec<value::Value>>, invariant::Error> {
        self.pipeline
            .suite
            .post_polish(&mut self.state, first_open, open_rules, budget)
    }

    /// Attaches a test [`lex::Tap`] hook intercepting subsequent runs and turns.
    #[cfg(feature = "testing")]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn tap(&mut self, tap: Box<dyn lex::Tap<D> + 'p>) {
        self.tap = Some(tap);
    }

    /// Returns a read-only reference to the case's shared [`state::MipState`].
    pub fn shared(&self) -> &state::MipState<kept::Kept<D>> {
        &self.state
    }

    /// Returns a mutable reference to the case's shared [`state::MipState`].
    pub fn shared_mut(&mut self) -> &mut state::MipState<kept::Kept<D>> {
        &mut self.state
    }

    /// Returns the warm-start LP basis of the first member that lends one for `level`.
    pub fn basis(&self, level: level::Id) -> Option<start::Start> {
        self.pipeline
            .methods
            .iter()
            .find_map(|method| method.basis(level))
    }

    /// Returns this case's proportional budget weight.
    pub fn lines(&self) -> u64 {
        self.opening.weight
    }

    /// Runs the pre-search pass and portfolio members at `level` within `budget`.
    ///
    /// On [`lex::Entry::Fresh`], switches to `level` with `allowance` and share `budget` before
    /// executing; on [`lex::Entry::Again`], continues from the existing level state.
    pub fn run(
        &mut self,
        level: level::View,
        schedule: schedule::Weighted,
        budget: work::Units,
        allowance: Option<work::Units>,
        entry: lex::Entry,
        watch: Option<&mut dyn lex::Observer<D>>,
    ) -> Result<portfolio::Ended, invariant::Error> {
        if entry == lex::Entry::Fresh {
            self.switch(level, allowance, Some(budget));
        }

        let before_spent = self.state.spent();
        let before_apart = self.state.apart();
        if let pre_search::Outcome::Ended(ended) =
            self.pipeline.pre_search.run(&mut self.state, budget)?
        {
            self.unreached();
            return Ok(ended);
        }
        if self.state.reading().closed() == state::Closure::Closed {
            self.unreached();
            return Ok(portfolio::Ended::Budget);
        }
        self.pipeline.first.pre_lp(&mut self.state)?;
        if self.state.reading().closed() == state::Closure::Closed {
            self.unreached();
            return Ok(portfolio::Ended::Budget);
        }
        let pre_net = self
            .state
            .spent()
            .less(before_spent)
            .less(self.state.apart().less(before_apart));
        let remaining = budget.less(pre_net);

        #[cfg(feature = "testing")]
        if let Some(tap) = self.tap.as_deref_mut() {
            if let Some(ran) = tap.run(
                &mut self.pipeline.methods,
                &mut self.state,
                remaining,
                schedule.slice(),
            ) {
                let ended = ran?;
                run::Run::close(&mut self.pipeline.methods, &mut self.state)?;
                return Ok(ended);
            }
            tap.opened();
        }
        #[cfg(feature = "testing")]
        let mut tap = self.tap.as_deref_mut();
        let mut watch = watch;
        let mut observe = |state: &state::MipState<kept::Kept<D>>,
                           given: portfolio::Given<method::Kind>| {
            if let Some(watch) = watch.as_deref_mut() {
                watch.slice(state, given);
            }
            #[cfg(feature = "testing")]
            if let Some(tap) = tap.as_deref_mut() {
                tap.sliced(state, &given);
            }
        };

        let ended = schedule.run(
            &mut self.pipeline.methods,
            &mut self.state,
            remaining,
            &mut observe,
            Some(&mut self.pipeline.first),
        )?;
        self.unreached();

        Ok(ended)
    }

    /// Switches the shared state to `level`, recording opening work, inherited cutoff, tie
    /// allowance, and initial level share.
    pub fn switch(
        &mut self,
        level: level::View,
        allowance: Option<work::Units>,
        share: Option<work::Units>,
    ) {
        self.opening.opened = self.state.spent();
        if self.state.domain().collected().is_some() {
            let point = self
                .state
                .incumbent()
                .map(|incumbent| incumbent.solution().point().values().to_vec());
            self.state.domain_mut().leave(point);
        }
        self.state.switch(level);
        self.opening.inherited = self.state.value();
        if let Some(value) = self.opening.inherited
            && self.state.domain().collected().is_some()
        {
            self.state.domain_mut().inherited(level.id(), value);
        }
        self.state.allow(allowance);
        self.state.portion(share);
    }

    /// Runs the pre-search pass once and opens portfolio members for turn-based execution.
    pub fn open(
        &mut self,
        schedule: schedule::Weighted,
        budget: work::Units,
    ) -> Result<pre_search::Opened, invariant::Error> {
        let ran = match self.pipeline.pre_search.run(&mut self.state, budget)? {
            pre_search::Outcome::Ended(ended) => {
                self.unreached();
                return Ok(pre_search::Opened::Ended(ended));
            }
            pre_search::Outcome::Ran => true,
            pre_search::Outcome::Skipped => false,
        };
        if self.state.reading().closed() == state::Closure::Closed {
            self.unreached();
            return Ok(pre_search::Opened::Ended(portfolio::Ended::Budget));
        }
        self.pipeline.first.pre_lp(&mut self.state)?;
        if self.state.reading().closed() == state::Closure::Closed {
            self.unreached();
            return Ok(pre_search::Opened::Ended(portfolio::Ended::Budget));
        }
        let opened = schedule.open(&mut self.pipeline.methods, &mut self.state)?;

        Ok(match ran {
            true => pre_search::Opened::Ran(opened),
            false => pre_search::Opened::Ready(opened),
        })
    }

    /// Closes all portfolio members after turn-based execution stops short of a terminal end.
    pub fn close(&mut self) -> Result<(), invariant::Error> {
        run::Run::close(&mut self.pipeline.methods, &mut self.state)
    }

    /// Advances an opened turn-based [`run::Run`] by at most `turn` work units within `budget`.
    pub fn turn(
        &mut self,
        run: &mut run::Run,
        schedule: schedule::Weighted,
        budget: work::Units,
        turn: work::Units,
        watch: Option<&mut dyn lex::Observer<D>>,
    ) -> Result<portfolio::Turned, invariant::Error> {
        #[cfg(feature = "testing")]
        let mut tap = self.tap.as_deref_mut();
        let mut watch = watch;
        let mut observe = |state: &state::MipState<kept::Kept<D>>,
                           given: portfolio::Given<method::Kind>| {
            #[cfg(feature = "testing")]
            if let Some(tap) = tap.as_deref_mut() {
                tap.turned(state);
            }
            #[cfg(not(feature = "testing"))]
            let _ = state;
            if let Some(watch) = watch.as_deref_mut() {
                watch.given(given);
            }
        };

        let turned = schedule.turn(
            run,
            &mut self.pipeline.methods,
            &mut self.state,
            schedule::Turn::new(budget, turn),
            &mut observe,
            Some(&mut self.pipeline.first),
        )?;
        if let portfolio::Turned::Ended(_) = turned {
            self.unreached();
        }

        Ok(turned)
    }

    /// Runs the pre-retry construction trial against `bound`, returning work spent and trial status.
    pub fn probe(
        &mut self,
        left: work::Units,
        bound: Option<proof::Proven>,
        offer: member::ProbeOffer,
        then: Option<level::Id>,
    ) -> Result<(work::Units, member::Trial), invariant::Error> {
        self.pipeline
            .suite
            .probe(&mut self.state, left, bound, offer, then)
    }

    /// Runs rescue construction when the level ended without an incumbent, returning work spent.
    pub fn seed(&mut self, left: work::Units) -> Result<work::Units, invariant::Error> {
        self.pipeline.suite.seed(&mut self.state, left)
    }

    /// Offers held closing trial points with zero work cost unless the incumbent already meets its bound.
    pub fn release(&mut self) -> Result<(), invariant::Error> {
        self.pipeline.suite.release(&mut self.state)
    }

    /// Retires level-local member state after reading lent steering points, then runs post-member polish.
    pub fn polish(
        &mut self,
        left: work::Units,
        beyond: work::Units,
    ) -> Result<polished::Polished, invariant::Error> {
        let lent: Vec<_> = self
            .pipeline
            .methods
            .iter()
            .filter_map(|method| method.steer(&self.state))
            .collect();
        // Retire level-local member allocations before the passes allocate their own.
        for method in self.pipeline.methods.iter_mut() {
            method.retire(&self.state);
        }
        // Read before the passes so an incumbent they improve from first-point still reads as its.
        let origin = match self.pipeline.first.gave(&self.state) {
            true => steered::IncumbentOrigin::FirstPoint,
            false => steered::IncumbentOrigin::Other,
        };

        let mut polished = self.pipeline.suite.polish(
            &mut self.state,
            &lent,
            suite::PolishContext {
                opened_at: self.opening.opened,
                inherited: self.opening.inherited,
                origin,
            },
            suite::PolishBudget { left, beyond },
        )?;
        if self.pipeline.suite.has_rescue()
            && self.state.value().is_none()
            && milp_core::space::shared::Shared::open(&self.state)
            && self.state.domain().collected().is_none()
            && !self.state.job().is_some_and(|job| {
                job.at(milp_core::control::Point::Polish) != milp_core::control::job::Verdict::Go
            })
        {
            let mut room = work::Units::new(u64::MAX);
            for method in self.pipeline.methods.iter_mut() {
                if self.state.value().is_some()
                    || !milp_core::space::shared::Shared::open(&self.state)
                    || room.get() == 0
                    || self.state.job().is_some_and(|job| {
                        job.at(milp_core::control::Point::Polish)
                            != milp_core::control::job::Verdict::Go
                    })
                {
                    break;
                }
                let pumped = method.rescue_pump(&mut self.state, room)?;
                room = room.less(pumped);
                polished = polished.add(polished::Polished::new(work::Units::new(0), pumped));
            }
        }

        Ok(polished)
    }

    /// Records wall-clock timing metadata on the case's ledger.
    pub fn time(&mut self, timing: ledger::Timing) {
        self.state.domain_mut().ledger_mut().time(timing);
    }

    /// Installs a hold limit on `level` in the case's shared state.
    pub fn hold(&mut self, limit: value::Value, level: level::Id) {
        self.state.hold(hold::Hold::new(level, limit));
    }

    // A run that ended before its members' opening round was over, closed with no point, counted
    // as an infeasible piece.
    fn unreached(&mut self) {
        let key = (self.state.level().id(), self.state.held().len());
        if self.pipeline.first.reached() != Some(key)
            && self.state.incumbent().is_none()
            && self.state.reading().closed() == state::Closure::Closed
        {
            self.state
                .domain_mut()
                .ledger_mut()
                .heuristic(|kept| kept.opened(Some(ledger::Reason::Infeasible)));
        }
    }
}

struct CasePipeline<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    pre_search: pre_search::PreSearch<'p, A>,
    methods: Vec<Box<dyn member::Member<kept::Kept<D>> + 'p>>,
    suite: suite::Suite<'p, A, D>,
    first: first_point::FirstPoint<'p, A, D>,
}

struct CaseOpening {
    weight: u64,
    opened: work::Units,
    inherited: Option<value::Value>,
}
