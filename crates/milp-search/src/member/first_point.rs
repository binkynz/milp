//! First-point feasibility stages run between the opening portfolio round and the first pick.

pub(crate) mod offer {
    //! Gate, evaluate, and charge first-point stage candidates and sub-solves through one shared offer handle, because child solves and manager steps must stop cleanly where the level budget or job limit ends.

    use std::cell::RefCell;

    use milp_core::control::{self, job, stop, tally, work};
    use milp_core::invariant;
    use milp_core::model::problem;
    use milp_core::presolve::postsolve;
    use milp_core::space::shared::Shared as _;
    use milp_core::space::{self, acceptor, method as core_method, point, shared};

    use crate::heur::{self, candidate, evaluator, ledger as heur_ledger, manager};
    use crate::ledger::{self, kept, route};
    use crate::member::first_point::spawn;
    use crate::portfolio::method;
    use crate::state;

    pub(crate) struct Target<'a, A> {
        pub(crate) mip: &'a problem::MipProblem,
        pub(crate) acceptor: &'a A,
        pub(crate) stage: &'a postsolve::Postsolve,
    }

    // Gates, evaluates, and charges first-point stage candidates and sub-solves.
    pub(crate) struct Offer<'s, 'a, A: acceptor::Acceptor, D: ledger::Hook> {
        state: &'s mut state::MipState<kept::Kept<D>>,
        target: Target<'a, A>,
        grain: work::Units,
        progress: Progress,
    }

    impl<'s, 'a, A, D> Offer<'s, 'a, A, D>
    where
        A: acceptor::Acceptor + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        pub(crate) fn new(
            state: &'s mut state::MipState<kept::Kept<D>>,
            target: Target<'a, A>,
            grain: work::Units,
        ) -> Offer<'s, 'a, A, D> {
            Offer {
                state,
                target,
                grain,
                progress: Progress::default(),
            }
        }

        pub(crate) fn state(&self) -> &state::MipState<kept::Kept<D>> {
            self.state
        }

        pub(crate) fn completed(&mut self, spent: work::Units, failed: Option<invariant::Error>) {
            self.progress.child = Some(
                self.progress
                    .child
                    .unwrap_or(work::Units::new(0))
                    .add(spent),
            );
            if self.progress.failed.is_none() {
                self.progress.failed = failed;
            }
        }

        pub(crate) fn failed(&mut self) -> Option<invariant::Error> {
            self.progress.failed.take()
        }

        pub(crate) fn finish(&mut self) {
            if let Some(running) = self.progress.running.take() {
                self.close(running.route, running.spent, heur_ledger::Found::Empty);
            }
        }

        pub(crate) fn unstarted(&mut self) {
            if self.closed() {
                return;
            }
            let level = self.state.level().id();
            let holds = self.state.held().len();
            self.state.start_failed_at(level, holds);
        }

        fn close(&mut self, route: route::Route, spent: work::Units, found: heur_ledger::Found) {
            match self.progress.child.take() {
                Some(child) => {
                    self.ended(route, spent.less(child), heur_ledger::Found::Empty);
                    self.ended(route::Route::Child, child, found);
                }
                None => self.ended(route, spent, found),
            }
        }

        fn ended(&mut self, route: route::Route, spent: work::Units, found: heur_ledger::Found) {
            tracing::debug!(
                stage = route.name(),
                work = spent.get(),
                found = ?found,
                "first_point"
            );
            self.state
                .domain_mut()
                .ledger_mut()
                .heuristic(|kept| kept.ran(route, spent, found));
        }

        fn charge(&mut self, spent: work::Units, counted: tally::Tally) {
            if let Some(running) = self.progress.running.as_mut() {
                running.spent = running.spent.add(spent);
            }
            if spent.get() > 0 {
                self.state.charge(spent);
            }
            milp_core::space::shared::Shared::count(self.state, counted);
        }

        fn inward(&self, point: point::Point) -> Option<point::Point> {
            self.target
                .acceptor
                .exact_inward(self.target.stage.crush(point)?)
        }

        fn offered(
            &mut self,
            route: Option<route::Route>,
            candidates: Vec<candidate::Candidate>,
        ) -> heur_ledger::Found {
            let original = route.is_some_and(route::Route::original);
            let mut outcome = heur_ledger::Found::Empty;
            for candidate in candidates {
                let crushed = match candidate {
                    own if !original => Some(own),
                    candidate::Candidate::Partial(point) => {
                        self.inward(point).map(candidate::Candidate::Partial)
                    }
                    candidate::Candidate::Complete(point) => {
                        self.inward(point).map(candidate::Candidate::Complete)
                    }
                    candidate::Candidate::Integral(point) => {
                        self.inward(point).map(candidate::Candidate::Integral)
                    }
                };
                let Some(crushed) = crushed else {
                    continue;
                };
                let mut meter = work::Meter::default();
                let mut pace = job::Pace::new(
                    self.state.job(),
                    control::Point::Heuristic,
                    work::Grain::new(self.grain, self.grain),
                );
                let evaluated = evaluator::Evaluator.evaluate_paced(
                    crushed,
                    self.target.mip,
                    (&space::Identity, self.target.acceptor),
                    None,
                    (&mut meter, &mut pace),
                );
                self.charge(meter.spent(), meter.tally());
                if let Err(candidate::Rejection::Refused(refusal)) = &evaluated
                    && !refusal.judged()
                {
                    return outcome;
                }
                let Some(solution) = evaluated
                    .ok()
                    .and_then(|solution| solution.outward(self.target.acceptor))
                else {
                    outcome = heur_ledger::Found::Refused;
                    continue;
                };
                self.state.advancing(method::Kind::FirstPoint);
                match self.state.offer(solution) {
                    shared::Offered::Improved => return heur_ledger::Found::Yes,
                    shared::Offered::Kept => outcome = heur_ledger::Found::Refused,
                }
            }

            outcome
        }

        fn closed(&self) -> bool {
            self.state.incumbent().is_some()
                || self.state.reading().closed() == state::Closure::Closed
        }

        fn flow(&self) -> manager::Flow {
            match self
                .state
                .job()
                .map(|job| job.at(control::Point::Heuristic))
            {
                None | Some(job::Verdict::Go) => manager::Flow::Go,
                Some(job::Verdict::Stop(stop::Cause::Frame)) => manager::Flow::Next,
                Some(job::Verdict::Stop(_)) => manager::Flow::Stop,
            }
        }
    }

    impl<A, D> manager::Caller for Offer<'_, '_, A, D>
    where
        A: acceptor::Acceptor + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        fn gate(&mut self, id: heur::Id, purpose: heur::Purpose) -> manager::Gate {
            self.finish();
            let route = route::Route::first(id);
            if (purpose == heur::Purpose::Start && self.closed())
                || self.flow() != manager::Flow::Go
            {
                self.state
                    .domain_mut()
                    .ledger_mut()
                    .heuristic(|kept| kept.gated(route));
                return manager::Gate::Closed;
            }
            self.progress.running = Some(RunningStage {
                route,
                spent: work::Units::new(0),
            });

            manager::Gate::Open
        }

        fn step(
            &mut self,
            _: heur::Id,
            step: heur::Step<Vec<candidate::Candidate>>,
            (spent, counted): (work::Units, tally::Tally),
        ) -> manager::Flow {
            self.charge(spent, counted);
            let found = match step {
                heur::Step::Yield => None,
                heur::Step::Done(candidates) => {
                    let route = self.progress.running.map(|running| running.route);
                    Some(self.offered(route, candidates))
                }
                heur::Step::Failed(_) => Some(heur_ledger::Found::Empty),
            };
            if let Some(found) = found
                && let Some(running) = self.progress.running.take()
            {
                self.close(running.route, running.spent, found);
            }
            if found == Some(heur_ledger::Found::Yes) {
                return manager::Flow::Stop;
            }

            self.flow()
        }
    }

    // Manager caller adapter sharing `Offer` via `RefCell` across stage steps and child sub-solves.
    pub(crate) struct Calling<'r, 's, 'a, A: acceptor::Acceptor, D: ledger::Hook> {
        offer: &'r RefCell<Offer<'s, 'a, A, D>>,
    }

    impl<'r, 's, 'a, A, D> Calling<'r, 's, 'a, A, D>
    where
        A: acceptor::Acceptor + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        pub(crate) fn new(offer: &'r RefCell<Offer<'s, 'a, A, D>>) -> Calling<'r, 's, 'a, A, D> {
            Calling { offer }
        }
    }

    impl<A, D> manager::Caller for Calling<'_, '_, '_, A, D>
    where
        A: acceptor::Acceptor + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        fn gate(&mut self, id: heur::Id, purpose: heur::Purpose) -> manager::Gate {
            match self.offer.try_borrow_mut() {
                Ok(mut offer) => manager::Caller::gate(&mut *offer, id, purpose),
                Err(_) => manager::Gate::Closed,
            }
        }

        fn step(
            &mut self,
            id: heur::Id,
            step: heur::Step<Vec<candidate::Candidate>>,
            spent: (work::Units, tally::Tally),
        ) -> manager::Flow {
            match self.offer.try_borrow_mut() {
                Ok(mut offer) => manager::Caller::step(&mut *offer, id, step, spent),
                Err(_) => manager::Flow::Stop,
            }
        }
    }

    // Sub-solve adapter forwarding first-point fixing child solves through the shared `Offer`.
    pub(crate) struct Completion<'r, 's, 'a, 'c, A: acceptor::Acceptor, D: ledger::Hook> {
        offer: &'r RefCell<Offer<'s, 'a, A, D>>,
        children: RefCell<&'c mut dyn spawn::Children<kept::Kept<D>>>,
    }

    impl<'r, 's, 'a, 'c, A, D> Completion<'r, 's, 'a, 'c, A, D>
    where
        A: acceptor::Acceptor + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        pub(crate) fn new(
            offer: &'r RefCell<Offer<'s, 'a, A, D>>,
            children: &'c mut dyn spawn::Children<kept::Kept<D>>,
        ) -> Completion<'r, 's, 'a, 'c, A, D> {
            Completion {
                offer,
                children: RefCell::new(children),
            }
        }
    }

    impl<A, D> core_method::SubSolve for Completion<'_, '_, '_, '_, A, D>
    where
        A: acceptor::Acceptor + space::Space,
        D: ledger::Hook<Witness = A::Witness>,
    {
        fn solve(
            &self,
            problem: &problem::MipProblem,
            budget: work::Units,
            meter: &mut work::Meter,
        ) -> core_method::SubSolveOutcome {
            let (Ok(mut offer), Ok(mut children)) =
                (self.offer.try_borrow_mut(), self.children.try_borrow_mut())
            else {
                return core_method::SubSolveOutcome::Unsolved;
            };
            let state = offer.state();
            let mut own = work::Meter::default();
            let (ended, failed) = children.solve(state, problem, budget, &mut own);
            meter.charge(own.spent(), own.tally());
            offer.completed(own.spent(), failed);

            ended
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct RunningStage {
        route: route::Route,
        spent: work::Units,
    }

    #[derive(Default)]
    struct Progress {
        running: Option<RunningStage>,
        child: Option<work::Units>,
        failed: Option<invariant::Error>,
    }
}
pub(crate) mod spawn {
    //! Run first-point child sub-solves and propagating stages over the held problem within the caller's budget and safety net, because original-model stages need bounded sub-solves and propagation without moving member shares.

    use std::sync::Arc;

    use milp_core::control::{job, work};
    use milp_core::invariant;
    use milp_core::model::{problem, row};
    use milp_core::space::method as core_method;
    use milp_core::space::shared::Shared as _;
    use milp_core::space::{acceptor, hold};
    use milp_simplex::row as engine_row;

    use crate::heur::first::{self, dive, fixing, rows as table};
    use crate::heur::{self, draw, jump};
    use crate::ledger::{self, kept};
    use crate::member::neighbourhood::child;
    use crate::member::{self, first_point, polish};
    use crate::portfolio::method;
    use crate::state;
    use crate::tree::{constants, lowered};

    // Runs a first-point stage's child sub-solve over a problem in the members' columns.
    pub(crate) trait Children<K: state::Domain> {
        fn solve(
            &mut self,
            state: &state::MipState<K>,
            problem: &problem::MipProblem,
            budget: work::Units,
            meter: &mut work::Meter,
        ) -> (core_method::SubSolveOutcome, Option<invariant::Error>);
    }

    // First-point child sub-solve runner over a fresh build of the members' domain.
    pub(crate) struct Spawn<'p, A: lowered::Lowered> {
        build: member::Build<'p, A>,
        nodes: u64,
        presolve: milp_core::presolve::settings::Settings,
        constants: constants::Constants,
        grain: work::Units,
    }

    impl<'p, A: lowered::Lowered> Spawn<'p, A> {
        pub(crate) fn new(
            build: member::Build<'p, A>,
            nodes: u64,
            presolve: milp_core::presolve::settings::Settings,
            constants: constants::Constants,
            grain: work::Units,
        ) -> Spawn<'p, A> {
            Spawn {
                build,
                nodes,
                presolve,
                constants,
                grain,
            }
        }
    }

    impl<A, K> Children<K> for Spawn<'_, A>
    where
        A: lowered::Lowered,
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        fn solve(
            &mut self,
            state: &state::MipState<K>,
            problem: &problem::MipProblem,
            budget: work::Units,
            meter: &mut work::Meter,
        ) -> (core_method::SubSolveOutcome, Option<invariant::Error>) {
            let domain = match (self.build)() {
                Ok(Some((_, domain, _))) => domain,
                Ok(None) => return (core_method::SubSolveOutcome::Unsolved, None),
                Err(error) => return (core_method::SubSolveOutcome::Unsolved, Some(error)),
            };
            let sub = child::Child::new(
                domain,
                child::ChildSpec {
                    parent: state.domain(),
                    level: milp_core::space::shared::Shared::level(state),
                    held: state.held().to_vec(),
                    cutoff: None,
                    stop: crate::member::neighbourhood::child::ChildStop::Best,
                    running: method::Kind::FirstPoint,
                },
                child::ChildLimits {
                    nodes: self.nodes,
                    presolve: self.presolve,
                    constants: self.constants,
                    slice: self.grain,
                    stall: None,
                    job: state.job().map(|job| job.sub(job.frame().half())),
                },
            );
            let mut own = work::Meter::default();
            let ended = core_method::SubSolve::solve(&sub, problem, budget, &mut own);
            meter.charge(own.spent(), own.tally().add(sub.counted()));

            (ended, sub.failed())
        }
    }

    // Constructs the held members' problem and propagating first-point stages (fixing, dives, jump).
    pub(crate) struct Propagating {
        settings: first_point::Settings,
        weights: work::Weights,
        grain: work::Units,
    }

    impl Propagating {
        const FIXING: u32 = 6;
        const CONSTRUCTED: u32 = 7;
        const DIVES: u32 = 8;
        pub(crate) const JUMP: u32 = 12;

        pub(crate) fn new(
            settings: first_point::Settings,
            weights: work::Weights,
            grain: work::Units,
        ) -> Propagating {
            Propagating {
                settings,
                weights,
                grain,
            }
        }

        pub(crate) fn capped<A, D>(
            &self,
            state: &mut state::MipState<kept::Kept<D>>,
            mip: &Arc<problem::MipProblem>,
            acceptor: &A,
        ) -> Result<Option<(Arc<first::Capped>, work::Units)>, invariant::Error>
        where
            A: acceptor::Acceptor + hold::HoldLowering,
            D: ledger::Hook<Witness = A::Witness>,
        {
            if self.settings.fix == polish::Switch::Off
                && self.settings.dives == polish::Switch::Off
                && self.settings.jump == polish::Switch::Off
            {
                return Ok(None);
            }
            let (caps, lowering) = member::Lowered::of(mip, acceptor, state, self.weights)?;
            let added = Propagating::limited(mip, state.held());
            let problem = match added.is_empty() {
                true => Arc::clone(mip),
                false => {
                    Propagating::appended(mip, added).map_or_else(|| Arc::clone(mip), Arc::new)
                }
            };

            Ok(Some((
                Arc::new(first::Capped::new(
                    problem,
                    Arc::clone(mip),
                    state.level().id(),
                    (caps.rows, caps.columns),
                )),
                lowering,
            )))
        }

        pub(crate) fn stages(
            &self,
            capped: &Arc<first::Capped>,
            held: usize,
            job: Option<&job::Job>,
        ) -> (Vec<Box<dyn heur::Heuristic>>, Vec<work::Units>) {
            let nonzeros = capped.nonzeros().max(1);
            let paced = |readings: u64| self.weights.polish(nonzeros.saturating_mul(readings));
            let mut heuristics: Vec<Box<dyn heur::Heuristic>> = Vec::new();
            let mut caps = Vec::new();
            if self.settings.fix == polish::Switch::On {
                let fixed = paced(self.settings.fix_readings);
                heuristics.push(Box::new(fixing::Fixing::new(
                    Arc::clone(capped),
                    self.settings.rules(),
                    heur::Id::new(Propagating::FIXING),
                    (fixed, self.weights),
                    (job.cloned(), work::Grain::new(self.grain, self.grain)),
                )));
                heuristics.push(Box::new(first::Constructed::new(
                    Arc::clone(capped),
                    heur::Id::new(Propagating::CONSTRUCTED),
                    (fixed, self.weights),
                    (job.cloned(), work::Grain::new(self.grain, self.grain)),
                )));
                caps.extend([fixed.add(self.grain), fixed.add(self.grain)]);
            }
            if self.settings.dives == polish::Switch::On {
                let dived = paced(self.settings.dive_readings);
                for variant in capped.dives(self.settings.dive_skip) {
                    let slot = first::Variant::ALL
                        .iter()
                        .position(|listed| listed == variant)
                        .and_then(|slot| u32::try_from(slot).ok())
                        .unwrap_or(0);
                    heuristics.push(Box::new(dive::Dive::new(
                        Arc::clone(capped),
                        (*variant, self.settings.dive_backtracks),
                        heur::Id::new(Propagating::DIVES.saturating_add(slot)),
                        (dived, self.weights),
                        (job.cloned(), work::Grain::new(self.grain, self.grain)),
                    )));
                    caps.push(dived.add(self.grain));
                }
            }
            if self.settings.jump == polish::Switch::On {
                let (rows, columns) = capped.caps();
                let table = Arc::new(table::Rows::new(
                    capped.problem(),
                    &hold::Caps::new(rows.to_vec(), columns.to_vec()),
                    &[],
                ));
                let jumped = paced(self.settings.jump_readings).min(self.settings.jump_ceiling);
                let limits = jump::Limits {
                    sample: self.settings.jump_sample,
                    idle: nonzeros.saturating_mul(self.settings.jump_idle),
                    total: first::Capped::reading(jumped, self.weights),
                    weight_cap: first_point::Settings::JUMP_WEIGHT_CAP,
                };
                let draw = draw::Draw::seeded(&[
                    u64::from(capped.level().get()),
                    u64::try_from(held).unwrap_or(u64::MAX),
                    u64::from(Propagating::JUMP),
                ]);
                let costs = Arc::new(first_point::level_costs(capped.problem(), capped.level()));
                heuristics.push(Box::new(
                    jump::Jump::new(
                        table,
                        heur::Id::new(Propagating::JUMP),
                        (limits, draw),
                        (self.grain, self.weights),
                    )
                    .with_costs(costs),
                ));
                caps.push(jumped.add(self.grain));
            }

            (heuristics, caps)
        }

        fn limited(problem: &problem::MipProblem, held: &[hold::Hold]) -> Vec<row::Row> {
            held.iter()
                .filter_map(|hold| {
                    let listed = problem.objectives().level(hold.level())?;
                    if listed.row().is_some() {
                        return None;
                    }
                    let upper = hold.limit().integral()?.checked_sub(listed.offset())?;
                    let terms = problem
                        .objectives()
                        .objective(listed.objective())?
                        .terms()
                        .to_vec();

                    Some(row::Row::new(
                        terms,
                        engine_row::Range::AtMost(i64::try_from(upper).ok()?),
                        row::Origin::Level(hold.level()),
                    ))
                })
                .collect()
        }

        fn appended(
            problem: &problem::MipProblem,
            added: Vec<row::Row>,
        ) -> Option<problem::MipProblem> {
            problem::MipProblem::new(
                problem.columns().clone(),
                row::Rows::new(
                    problem
                        .rows()
                        .iter()
                        .map(|(_, listed)| listed.clone())
                        .chain(added)
                        .collect(),
                ),
                problem.indicators().clone(),
                problem.objectives().clone(),
                problem.tie().clone(),
                problem.priorities().clone(),
                problem.annotations().clone(),
            )
            .keyed(problem.keys().clone())
            .ok()
        }
    }
}

use std::cell::RefCell;
use std::sync::Arc;

use milp_core::control::{self, job, tally, work};
use milp_core::invariant;
use milp_core::lp::domain;
use milp_core::lp::structure::slots;
use milp_core::model::{level, problem, ratio, value};
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, hold};

use crate::heur::first::{self, boxes, rows, sweep};
use crate::heur::{self, construction, manager};
use crate::ledger::{self, kept};
use crate::member::{self, polish};
use crate::portfolio::{self, run};
use crate::state;

/// Whether the first-point feasibility stages run after a level's opening round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Disabled; stages never run.
    Off,
    /// Run when the opening round left the level open without an incumbent.
    NoIncumbent,
}

/// Scope controlling the compact LP-free pre-LP heuristic pass before the root LP solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PreLpScope {
    /// Disabled; no LP-free construction runs before the root LP.
    #[default]
    Off,
    /// Run compact LP-free constructions (`Lock`, `Cost`, 1-sweep, and `Jump` up to `512K` work)
    /// before the root LP on large models (`cols >= 12_000 || nonzeros >= 100_000`), without
    /// suppressing post-LP [`FirstPoint`] stages if no incumbent is found.
    Large,
}

/// Configuration for all first-point feasibility stages (boxes, sweep, fixing, child, dives, jump).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether first-point stages run on unheld levels.
    pub mode: Mode,
    /// Pre-LP compact LP-free construction pass scope before the root LP solve.
    pub pre_lp: PreLpScope,
    /// Maximum one-opt sweeps over the original problem.
    pub sweeps: u32,
    /// Entry reading limit for the one-opt sweep in multiples of nonzeros.
    pub sweep_readings: u64,
    /// Entry reading limit for each box point in multiples of nonzeros.
    pub box_readings: u64,
    /// Whether lock-guided fixing and its trailing construction run.
    pub fix: polish::Switch,
    /// Entry reading limit for fixing and construction in multiples of nonzeros.
    pub fix_readings: u64,
    /// Maximum backtracks allowed in lock-guided fixing.
    pub fix_backtracks: u64,
    /// Propagation narrowing mode during lock-guided fixing.
    pub fix_narrowing: construction::Narrowing,
    /// Tie-breaking rule during lock-guided fixing.
    pub fix_ties: first::Ties,
    /// Whether a stalled fixing spawns a bounded child sub-solve.
    pub child: polish::Switch,
    /// Minimum fixed-integer ratio required before spawning a child sub-solve.
    pub child_share: ratio::Ratio,
    /// Maximum branch-and-bound nodes solved by a fixing child.
    pub child_nodes: u64,
    /// Reading limit for the fixing child in multiples of its own nonzeros.
    pub child_readings: u64,
    /// Whether propagation dives run.
    pub dives: polish::Switch,
    /// Maximum backtracks per propagation dive.
    pub dive_backtracks: u64,
    /// Entry reading limit per propagation dive in multiples of nonzeros.
    pub dive_readings: u64,
    /// Continuous-column share threshold above which propagation dives are skipped.
    pub dive_skip: ratio::Ratio,
    /// Whether weighted feasibility jump runs after dives.
    pub jump: polish::Switch,
    /// Candidate column sample size per jump move.
    pub jump_sample: u32,
    /// Total entry reading limit for jump in multiples of nonzeros.
    pub jump_readings: u64,
    /// Idle reading limit without sufficient penalty drop before jump stops.
    pub jump_idle: u64,
    /// Maximum work-unit cap for weighted feasibility jump.
    pub jump_ceiling: work::Units,
}

impl Settings {
    /// Default maximum one-opt sweeps.
    pub const SWEEPS: u32 = 5;
    /// Default sweep reading multiple.
    pub const SWEEP_READINGS: u64 = 12;
    /// Default box-point reading multiple.
    pub const BOX_READINGS: u64 = 1;
    /// Default lock-guided fixing reading multiple.
    pub const FIX_READINGS: u64 = 8;
    /// Default lock-guided fixing backtrack limit.
    pub const FIX_BACKTRACKS: u64 = 0;
    /// Default minimum fixed-integer ratio `(numerator, denominator)` for child solves.
    pub const CHILD_SHARE: (u32, u32) = (1, 2);
    /// Default child node limit.
    pub const CHILD_NODES: u64 = 1;
    /// Default child reading multiple.
    pub const CHILD_READINGS: u64 = 8;
    /// Minimum work cap for a fixing child (`8` grains of `8,192` units).
    pub const CHILD_FLOOR: u64 = 1 << 16;
    /// Maximum work cap for a fixing child (`64` grains of `8,192` units).
    pub const CHILD_CEILING: u64 = 1 << 19;
    /// Default backtrack limit per propagation dive.
    pub const DIVE_BACKTRACKS: u64 = 10;
    /// Default reading multiple per propagation dive.
    pub const DIVE_READINGS: u64 = 8;
    /// Default continuous-column share `(numerator, denominator)` above which dives skip.
    pub const DIVE_SKIP: (u32, u32) = (95, 100);
    /// Default jump candidate sample size.
    pub const JUMP_SAMPLE: u32 = 25;
    /// Default jump reading multiple.
    pub const JUMP_READINGS: u64 = 1_024;
    /// Default jump idle reading multiple.
    pub const JUMP_IDLE: u64 = 128;
    /// Maximum work cap for jump (`512` grains of `8,192` units).
    pub const JUMP_CEILING: u64 = 1 << 22;
    /// Row-weight ceiling triggering weight halving in jump.
    pub const JUMP_WEIGHT_CAP: u64 = 1 << 20;

    /// Returns the calibrated preset enabling box points, sweep, lock-guided fixing, and dives.
    pub fn started() -> Settings {
        Settings {
            mode: Mode::NoIncumbent,
            fix: polish::Switch::On,
            dives: polish::Switch::On,
            ..Settings::default()
        }
    }

    /// Returns `true` when first-point stages are enabled.
    pub fn on(&self) -> bool {
        self.mode != Mode::Off
    }

    /// Builds [`first::Rules`] for lock-guided fixing, including child settings when enabled.
    pub fn rules(&self) -> first::Rules {
        first::Rules {
            backtracks: self.fix_backtracks,
            narrowing: self.fix_narrowing,
            ties: self.fix_ties,
            child: (self.child == polish::Switch::On).then_some(first::Child {
                share: self.child_share,
                readings: self.child_readings,
                floor: work::Units::new(Settings::CHILD_FLOOR),
                ceiling: work::Units::new(Settings::CHILD_CEILING),
            }),
        }
    }
}

impl Default for Settings {
    fn default() -> Settings {
        let (share, of) = Settings::CHILD_SHARE;
        let (skip, out_of) = Settings::DIVE_SKIP;

        Settings {
            mode: Mode::Off,
            pre_lp: PreLpScope::Off,
            sweeps: Settings::SWEEPS,
            sweep_readings: Settings::SWEEP_READINGS,
            box_readings: Settings::BOX_READINGS,
            fix: polish::Switch::Off,
            fix_readings: Settings::FIX_READINGS,
            fix_backtracks: Settings::FIX_BACKTRACKS,
            fix_narrowing: construction::Narrowing::Placed,
            fix_ties: first::Ties::Bounds,
            child: polish::Switch::Off,
            child_share: ratio::Ratio::new(share, of).unwrap_or(ratio::Ratio::ZERO),
            child_nodes: Settings::CHILD_NODES,
            child_readings: Settings::CHILD_READINGS,
            dives: polish::Switch::Off,
            dive_backtracks: Settings::DIVE_BACKTRACKS,
            dive_readings: Settings::DIVE_READINGS,
            dive_skip: ratio::Ratio::new(skip, out_of).unwrap_or(ratio::Ratio::ZERO),
            jump: polish::Switch::Off,
            jump_sample: Settings::JUMP_SAMPLE,
            jump_readings: Settings::JUMP_READINGS,
            jump_idle: Settings::JUMP_IDLE,
            jump_ceiling: work::Units::new(Settings::JUMP_CEILING),
        }
    }
}

/// First-point feasibility stage coordinator invoked once per `(level, holds)` between the
/// members' opening round and sequential continuation.
pub struct FirstPoint<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    builders: Builders<'p, A>,
    config: StageConfig,
    children: Box<dyn spawn::Children<kept::Kept<D>> + 'p>,
    history: StageHistory,
}

impl<'p, A, D> FirstPoint<'p, A, D>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: ledger::Hook<Witness = A::Witness>,
{
    /// Returns the `(level, hold_count)` at which the opening-round hook was last reached.
    pub fn reached(&self) -> Option<(level::Id, usize)> {
        self.history.reached.map(|key| (key.level, key.holds))
    }

    /// Returns `true` when `state`'s active incumbent still has the value these stages found here.
    pub fn gave(&self, state: &state::MipState<kept::Kept<D>>) -> bool {
        match (self.history.given, state.value()) {
            (Some(given), Some(value)) => {
                given.key
                    == StageKey {
                        level: state.level().id(),
                        holds: state.held().len(),
                    }
                    && given.value == value
            }
            (None, _) | (Some(_), None) => false,
        }
    }

    pub(crate) fn new(
        original: member::Original<'p>,
        build: member::Build<'p, A>,
        settings: Settings,
        weights: work::Weights,
        grain: work::Units,
        children: Box<dyn spawn::Children<kept::Kept<D>> + 'p>,
    ) -> FirstPoint<'p, A, D> {
        FirstPoint {
            builders: Builders { original, build },
            config: StageConfig {
                settings,
                weights,
                grain,
            },
            children,
            history: StageHistory::default(),
        }
    }

    fn reason(
        _methods: &[Box<dyn member::Member<kept::Kept<D>> + '_>],
        _run: &run::Run,
        state: &state::MipState<kept::Kept<D>>,
    ) -> ledger::Reason {
        if state.reading().closed() == state::Closure::Closed {
            return ledger::Reason::Infeasible;
        }

        ledger::Reason::Absent
    }

    fn halted(state: &state::MipState<kept::Kept<D>>) -> bool {
        state
            .job()
            .is_some_and(|job| job.at(control::Point::Heuristic) != job::Verdict::Go)
    }

    fn stages(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        left: work::Units,
    ) -> Result<(), invariant::Error> {
        if FirstPoint::<A, D>::halted(state) {
            return Ok(());
        }
        let Some(prepared) = self.prepare(state, Some(left))? else {
            return Ok(());
        };
        let PreparedStages {
            original,
            stage,
            mip,
            acceptor,
            rows,
            costs,
            mut room,
        } = prepared;
        let nonzeros = rows.nonzeros().max(1);
        let columns = u64::try_from(rows.boxes().len()).unwrap_or(u64::MAX);
        let paced = (self.config.grain, self.config.weights);
        let mut heuristics: Vec<Box<dyn heur::Heuristic>> = first::Kind::ALL
            .iter()
            .zip(0_u32..)
            .map(|(kind, slot)| {
                Box::new(boxes::Boxes::new(
                    Arc::clone(&rows),
                    Arc::clone(&costs),
                    *kind,
                    heur::Id::new(slot),
                    paced,
                )) as Box<dyn heur::Heuristic>
            })
            .collect();
        let swept = nonzeros.saturating_mul(self.config.settings.sweep_readings);
        heuristics.push(Box::new(sweep::Sweep::new(
            Arc::clone(&rows),
            heur::Id::new(5),
            (self.config.settings.sweeps, swept),
            paced,
        )));
        let boxed = self.config.weights.polish(
            nonzeros
                .saturating_mul(self.config.settings.box_readings.saturating_add(1))
                .saturating_add(columns.saturating_mul(6)),
        );
        let mut caps: Vec<work::Units> = (0..5)
            .map(|_| boxed.add(self.config.grain))
            .chain([self.config.weights.polish(swept).add(self.config.grain)])
            .collect();
        let propagating =
            spawn::Propagating::new(self.config.settings, self.config.weights, self.config.grain);
        if let Some((capped, lowering)) = propagating.capped(state, &mip, &acceptor)? {
            state.charge(lowering);
            if lowering.get() > 0 {
                milp_core::space::shared::Shared::count(state, tally::Tally::charged(lowering));
            }
            room = room.less(lowering);
            if FirstPoint::<A, D>::halted(state) {
                return Ok(());
            }
            let (more, capped_caps) = propagating.stages(&capped, state.held().len(), state.job());
            heuristics.extend(more);
            caps.extend(capped_caps);
        }
        if FirstPoint::<A, D>::halted(state) {
            return Ok(());
        }
        let domain = domain::Domain::new(
            rows.boxes()
                .iter()
                .map(|(lower, upper)| domain::Interval::new(*lower, *upper))
                .collect(),
        );
        let slots = slots::Slots::new(None, None, None, None, None);
        let stages_began = state.spent();
        let offer = RefCell::new(offer::Offer::new(
            state,
            offer::Target {
                mip: &mip,
                acceptor: &acceptor,
                stage: &stage,
            },
            self.config.grain,
        ));
        {
            let completion = offer::Completion::new(&offer, &mut *self.children);
            let view = heur::View::new(&original, &domain, None, None, None, &slots, &completion);
            manager::Manager::new(heuristics).run(
                heur::Timing::BeforeLp,
                &view,
                &caps,
                &mut offer::Calling::new(&offer),
            );
        }
        let mut offer = offer.into_inner();
        offer.finish();
        offer.unstarted();
        let failed = offer.failed();
        let past = state.spent().less(stages_began).less(room);
        if past.get() > 0 {
            milp_core::space::shared::Shared::count(state, tally::Tally::passed(past));
        }

        failed.map_or(Ok(()), Err)
    }

    /// Runs the compact LP-free pre-LP pass on large models (`cols >= 12_000 || nonzeros >= 100_000`)
    /// without marking `history.reached` or calling `unstarted`, so post-LP [`FirstPoint`] stages
    /// still run if no incumbent is found.
    pub(crate) fn pre_lp(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
    ) -> Result<(), invariant::Error> {
        if self.config.settings.pre_lp != PreLpScope::Large
            || !self.config.settings.on()
            || state.incumbent().is_some()
            || state.reading().closed() == state::Closure::Closed
            || FirstPoint::<A, D>::halted(state)
        {
            return Ok(());
        }
        let key = StageKey {
            level: state.level().id(),
            holds: state.held().len(),
        };
        if self.history.pre_lp_ran == Some(key) {
            return Ok(());
        }
        self.history.pre_lp_ran = Some(key);

        let Some(prepared) = self.prepare(state, None)? else {
            return Ok(());
        };
        let PreparedStages {
            original,
            stage,
            mip,
            acceptor,
            rows,
            costs,
            room: _,
        } = prepared;
        let nonzeros = rows.nonzeros().max(1);
        let columns = u64::try_from(rows.boxes().len()).unwrap_or(u64::MAX);
        if columns < 12_000 && nonzeros < 100_000 {
            return Ok(());
        }
        let paced = (self.config.grain, self.config.weights);
        let mut heuristics: Vec<Box<dyn heur::Heuristic>> = [first::Kind::Lock, first::Kind::Cost]
            .into_iter()
            .zip(0_u32..)
            .map(|(kind, slot)| {
                Box::new(boxes::Boxes::new(
                    Arc::clone(&rows),
                    Arc::clone(&costs),
                    kind,
                    heur::Id::new(slot),
                    paced,
                )) as Box<dyn heur::Heuristic>
            })
            .collect();
        let swept = nonzeros.saturating_mul(2);
        heuristics.push(Box::new(sweep::Sweep::new(
            Arc::clone(&rows),
            heur::Id::new(5),
            (1, swept),
            paced,
        )));
        let boxed = self.config.weights.polish(
            nonzeros
                .saturating_mul(2)
                .saturating_add(columns.saturating_mul(6)),
        );
        let mut caps: Vec<work::Units> = (0..2)
            .map(|_| boxed.add(self.config.grain))
            .chain([self.config.weights.polish(swept).add(self.config.grain)])
            .collect();

        let propagating =
            spawn::Propagating::new(self.config.settings, self.config.weights, self.config.grain);
        if let Some((capped, lowering)) = propagating.capped(state, &mip, &acceptor)? {
            state.charge(lowering);
            if lowering.get() > 0 {
                milp_core::space::shared::Shared::count(state, tally::Tally::charged(lowering));
            }
            if FirstPoint::<A, D>::halted(state) {
                return Ok(());
            }
            let (rows_cap, cols_cap) = capped.caps();
            let table = Arc::new(rows::Rows::new(
                capped.problem(),
                &hold::Caps::new(rows_cap.to_vec(), cols_cap.to_vec()),
                &[],
            ));
            let jump_cap = work::Units::new(1 << 19);
            let jumped = self
                .config
                .weights
                .polish(nonzeros.saturating_mul(self.config.settings.jump_readings))
                .min(jump_cap);
            let limits = crate::heur::jump::Limits {
                sample: self.config.settings.jump_sample,
                idle: nonzeros.saturating_mul(self.config.settings.jump_idle),
                total: first::Capped::reading(jumped, self.config.weights),
                weight_cap: Settings::JUMP_WEIGHT_CAP,
            };
            let draw = crate::heur::draw::Draw::seeded(&[
                u64::from(capped.level().get()),
                u64::try_from(state.held().len()).unwrap_or(u64::MAX),
                12_u64,
            ]);
            let costs = Arc::new(level_costs(capped.problem(), capped.level()));
            heuristics.push(Box::new(
                crate::heur::jump::Jump::new(table, heur::Id::new(12), (limits, draw), paced)
                    .with_costs(costs),
            ));
            caps.push(jumped.add(self.config.grain));
        }
        if FirstPoint::<A, D>::halted(state) {
            return Ok(());
        }
        let domain = domain::Domain::new(
            rows.boxes()
                .iter()
                .map(|(lower, upper)| domain::Interval::new(*lower, *upper))
                .collect(),
        );
        let slots = slots::Slots::new(None, None, None, None, None);
        let offer = RefCell::new(offer::Offer::new(
            state,
            offer::Target {
                mip: &mip,
                acceptor: &acceptor,
                stage: &stage,
            },
            self.config.grain,
        ));
        {
            let completion = offer::Completion::new(&offer, &mut *self.children);
            let view = heur::View::new(&original, &domain, None, None, None, &slots, &completion);
            manager::Manager::new(heuristics).run(
                heur::Timing::BeforeLp,
                &view,
                &caps,
                &mut offer::Calling::new(&offer),
            );
        }
        let mut offer = offer.into_inner();
        offer.finish();
        offer.failed().map_or(Ok(()), Err)
    }

    fn prepare(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        left: Option<work::Units>,
    ) -> Result<Option<PreparedStages<A>>, invariant::Error> {
        let Some((original, held, stage)) = (self.builders.original)()? else {
            return Ok(None);
        };
        let Some((mip, acceptor, read)) = (self.builders.build)()? else {
            return Ok(None);
        };
        let hold::Lowered {
            caps,
            read: lowered,
        } = hold::Limits::of(&original, &held, state.held())?;
        let formed = self
            .config
            .weights
            .read(read)
            .add(self.config.weights.propagation(lowered));
        if formed.get() > 0 {
            state.charge(formed);
        }
        if read > 0 || lowered > 0 || formed.get() > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read)
                    .add(tally::Tally::propagation(lowered))
                    .add(tally::Tally::charged(formed)),
            );
        }
        let room = left.map_or(work::Units::new(0), |left| left.less(formed));
        if FirstPoint::<A, D>::halted(state) {
            return Ok(None);
        }
        let rows = Arc::new(rows::Rows::new(
            &original,
            &caps,
            &FirstPoint::<A, D>::unlisted(&original, state.held()),
        ));
        if rows.emptied() {
            return Ok(None);
        }
        let costs = Arc::new(FirstPoint::<A, D>::costs(&original, state.level().id()));

        Ok(Some(PreparedStages {
            original,
            stage,
            mip,
            acceptor,
            rows,
            costs,
            room,
        }))
    }

    fn unlisted(original: &problem::MipProblem, held: &[hold::Hold]) -> Vec<first::Limit> {
        held.iter()
            .filter_map(|hold| {
                let listed = original.objectives().level(hold.level())?;
                if listed.row().is_some() {
                    return None;
                }
                let upper = hold.limit().integral()?.checked_sub(listed.offset())?;
                let terms = original
                    .objectives()
                    .objective(listed.objective())?
                    .terms()
                    .to_vec();

                Some(first::Limit::new(terms, upper))
            })
            .collect()
    }

    fn costs(original: &problem::MipProblem, level: level::Id) -> Vec<i64> {
        level_costs(original, level)
    }
}

fn level_costs(original: &problem::MipProblem, level: level::Id) -> Vec<i64> {
    let mut costs = vec![0_i64; original.columns().len()];
    let terms = original
        .objectives()
        .level(level)
        .and_then(|listed| original.objectives().objective(listed.objective()))
        .map_or(&[][..], |objective| objective.terms());
    for (column, value) in terms {
        if let Some(cost) = costs.get_mut(column.slot()) {
            *cost = *value;
        }
    }

    costs
}

impl<'p, A, D> portfolio::Opened<kept::Kept<D>> for FirstPoint<'p, A, D>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: ledger::Hook<Witness = A::Witness>,
{
    fn opened(
        &mut self,
        methods: &[Box<dyn member::Member<kept::Kept<D>> + '_>],
        run: &run::Run,
        state: &mut state::MipState<kept::Kept<D>>,
        // Remaining portfolio share budget is used only to book past-share work into `tally.past()`,
        // never to gate or cap stages (strict prefix determinism).
        left: work::Units,
    ) -> Result<(), invariant::Error> {
        let key = StageKey {
            level: state.level().id(),
            holds: state.held().len(),
        };
        if self.history.reached == Some(key) {
            return Ok(());
        }
        self.history.reached = Some(key);
        let bare = state.incumbent().is_none();
        let reason = bare.then(|| FirstPoint::<A, D>::reason(methods, run, state));
        state
            .domain_mut()
            .ledger_mut()
            .heuristic(|kept| kept.opened(reason));
        if !self.config.settings.on() || !bare || reason == Some(ledger::Reason::Infeasible) {
            return Ok(());
        }
        self.stages(state, left)?;
        self.history.given = state.value().map(|value| GivenValue { key, value });

        Ok(())
    }
}

struct Builders<'p, A> {
    original: member::Original<'p>,
    build: member::Build<'p, A>,
}

#[derive(Clone, Copy, Debug)]
struct StageConfig {
    settings: Settings,
    weights: work::Weights,
    grain: work::Units,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StageKey {
    level: level::Id,
    holds: usize,
}

#[derive(Clone, Copy, Debug)]
struct GivenValue {
    key: StageKey,
    value: value::Value,
}

#[derive(Default)]
struct StageHistory {
    pre_lp_ran: Option<StageKey>,
    reached: Option<StageKey>,
    given: Option<GivenValue>,
}

struct PreparedStages<A> {
    original: Arc<problem::MipProblem>,
    stage: Arc<milp_core::presolve::postsolve::Postsolve>,
    mip: Arc<problem::MipProblem>,
    acceptor: A,
    rows: Arc<rows::Rows>,
    costs: Arc<Vec<i64>>,
    room: work::Units,
}
