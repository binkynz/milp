//! Relaxation-induced neighbourhood search pass over a level's incumbent.

pub(crate) mod child {
    //! Isolated sub-solve execution for neighbourhood and first-point child MIPs.

    use std::cell::Cell;
    use std::sync::Arc;

    use milp_core::control::{self, job, tally, work};
    use milp_core::invariant;
    use milp_core::model::{column, level, problem};
    use milp_core::presolve::{self, outcome as presolved, postsolve, settings};
    use milp_core::space::Space as _;
    use milp_core::space::{self, hold, method, point, shared};

    use crate::heur::{candidate, evaluator};
    use crate::member::crushed;
    use crate::member::neighbourhood;
    use crate::state;
    use crate::tree::{constants, lowered};

    /// Whether a neighbourhood child runs for the best incumbent or stops on its first feasible point.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum ChildStop {
        #[default]
        Best,
        FirstIncumbent,
    }

    pub(crate) struct ChildSpec<'a, K: state::Domain> {
        pub(crate) parent: &'a K,
        pub(crate) level: level::View,
        pub(crate) held: Vec<hold::Hold>,
        pub(crate) cutoff: Option<point::Point>,
        pub(crate) stop: ChildStop,
        pub(crate) running: K::Method,
    }

    pub(crate) struct ChildLimits {
        pub(crate) nodes: u64,
        pub(crate) presolve: settings::Settings,
        pub(crate) constants: constants::Constants,
        pub(crate) slice: work::Units,
        pub(crate) stall: Option<work::Units>,
        pub(crate) job: Option<job::Job>,
    }

    // Single-shot silenced sub-solve over a child MIP with presolve and parent holds.
    pub(crate) struct Child<'a, A: lowered::Lowered, K: state::Domain> {
        domain: Cell<Option<A>>,
        spec: ChildSpec<'a, K>,
        limits: ChildLimits,
        outcome: ChildOutcome,
    }

    impl<'a, A, K> Child<'a, A, K>
    where
        A: lowered::Lowered,
        K: state::Domain<Witness = A::Witness>,
    {
        pub(crate) fn new(
            domain: A,
            spec: ChildSpec<'a, K>,
            limits: ChildLimits,
        ) -> Child<'a, A, K> {
            Child {
                domain: Cell::new(Some(domain)),
                spec,
                limits,
                outcome: ChildOutcome::default(),
            }
        }

        pub(crate) fn solved(&self) -> u64 {
            self.outcome.solved.get()
        }

        pub(crate) fn counted(&self) -> tally::Tally {
            self.outcome.counted.get()
        }

        pub(crate) fn failed(&self) -> Option<invariant::Error> {
            self.outcome.failed.get()
        }

        fn run(
            &self,
            child: &problem::MipProblem,
            budget: work::Units,
            meter: &mut work::Meter,
        ) -> method::SubSolveOutcome {
            let Some(own) = self.domain.take() else {
                return method::SubSolveOutcome::Unsolved;
            };
            if self
                .limits
                .job
                .as_ref()
                .is_some_and(|job| job.at(control::Point::Setup) != job::Verdict::Go)
            {
                return method::SubSolveOutcome::Unsolved;
            }
            let ran = presolve::Presolve::new(self.limits.presolve).run(child, &own);
            let entries = ran.entries();
            let charge_read = |meter: &mut work::Meter| {
                let units = self.limits.constants.weights().read(entries);
                if entries > 0 || units.get() > 0 {
                    meter.charge(
                        units,
                        tally::Tally::read(entries).add(tally::Tally::charged(units)),
                    );
                }
            };
            let (reduced, postsolve) = match ran {
                presolved::Outcome::Reduced(reduced) => (
                    Arc::clone(reduced.problem()),
                    Arc::clone(reduced.postsolve()),
                ),
                presolved::Outcome::Unchanged(_) | presolved::Outcome::Stopped(_) => (
                    Arc::new(child.clone()),
                    Arc::new(postsolve::Postsolve::identity()),
                ),
                presolved::Outcome::Infeasible(_) => {
                    charge_read(meter);
                    return match self.spec.cutoff {
                        Some(_) => method::SubSolveOutcome::Unsolved,
                        None => method::SubSolveOutcome::Infeasible,
                    };
                }
            };
            let settled = self.spec.cutoff.as_ref().map(|cutoff| {
                let mut values = child
                    .columns()
                    .iter()
                    .map(
                        |(id, listed)| match (listed.integrality(), postsolve.status(id)) {
                            (
                                column::Integrality::Continuous,
                                Some(postsolve::Fate::Fixed { value, .. }),
                            ) => Some(value),
                            _ => cutoff.value(id),
                        },
                    )
                    .collect::<Option<Vec<i64>>>()
                    .unwrap_or_default();
                postsolve.settle_substituted(&mut values, |id| {
                    child.columns().get(id).is_some_and(|listed| {
                        listed.integrality() == column::Integrality::Continuous
                    })
                });

                point::Point::new(values)
            });
            let domain = crushed::Crushed::new(own, postsolve);
            let inward = match settled.map(|settled| domain.exact_inward(settled)) {
                Some(None) => {
                    charge_read(meter);
                    return method::SubSolveOutcome::Unsolved;
                }
                Some(Some(inward)) => Some(inward),
                None => None,
            };
            let mut state = state::MipState::new(
                neighbourhood::Board::new(self.spec.parent),
                self.spec.level,
                self.spec.running,
            );
            for held in &self.spec.held {
                state.hold(*held);
            }
            if let Some(job) = &self.limits.job {
                state.lend(job.clone());
            }
            let mut started = work::Meter::default();
            let cutoff = match inward {
                Some(inward) => {
                    let checked = evaluator::Evaluator.evaluate(
                        candidate::Candidate::Integral(inward),
                        &reduced,
                        &space::Identity,
                        &domain,
                        None,
                        &mut started,
                    );
                    meter.charge(started.spent(), started.tally());
                    let Some(start) = checked.ok().and_then(|start| start.outward(&domain)) else {
                        charge_read(meter);
                        return method::SubSolveOutcome::Unsolved;
                    };
                    if state.offer(start) != shared::Offered::Improved {
                        charge_read(meter);
                        return method::SubSolveOutcome::Unsolved;
                    }
                    let Some(cutoff) = state.value() else {
                        charge_read(meter);
                        return method::SubSolveOutcome::Unsolved;
                    };
                    Some(cutoff)
                }
                None => None,
            };
            let mut formed = Some(method::Formed::Ready(
                reduced,
                domain,
                method::Read {
                    entries,
                    removed: 0,
                },
            ));
            let mut search = crate::tree::Search::new(
                move || {
                    formed
                        .take()
                        .ok_or_else(|| invariant::Error::new(&"neighbourhood::child::form"))
                },
                self.limits.constants,
            );
            let mut spent = work::Units::new(0);
            let mut advanced = false;
            let mut job_stopped = false;
            let done = loop {
                if started.spent().add(spent) >= budget
                    || milp_core::space::shared::Shared::counters(&state).nodes()
                        >= self.limits.nodes
                    || self.limits.stall.is_some_and(|stall| {
                        started.spent().add(spent) >= stall && state.value() == cutoff
                    })
                {
                    break false;
                }
                advanced = true;
                let since = self.limits.job.as_ref().map(job::Job::mark);
                match milp_core::space::method::Method::advance(
                    &mut search,
                    &mut state,
                    self.limits.slice,
                ) {
                    Ok(method::Progress::Working { spent: slice, .. }) => {
                        spent = spent.add(slice);
                        if !milp_core::space::shared::Shared::open(&state)
                            || (self.spec.stop == ChildStop::FirstIncumbent
                                && state.incumbent().is_some())
                        {
                            break true;
                        }
                        if job::Job::after(
                            self.limits.job.as_ref(),
                            since,
                            slice,
                            control::Point::NodeAction,
                        )
                        .is_some()
                        {
                            job_stopped = true;
                            break false;
                        }
                    }
                    Ok(method::Progress::Finished { spent: slice, .. }) => {
                        spent = spent.add(slice);
                        break search.exhausted()
                            || !milp_core::space::shared::Shared::open(&state);
                    }
                    Ok(method::Progress::Stopped { spent: slice, .. }) => {
                        spent = spent.add(slice);
                        if self
                            .limits
                            .job
                            .as_ref()
                            .is_some_and(|j| j.stopped().is_some())
                        {
                            job_stopped = true;
                        }
                        break false;
                    }
                    Err(error) => {
                        self.outcome.failed.set(Some(error));
                        break false;
                    }
                }
                if !milp_core::space::shared::Shared::open(&state)
                    || (self.spec.stop == ChildStop::FirstIncumbent && state.incumbent().is_some())
                {
                    break true;
                }
            };
            if !advanced {
                charge_read(meter);
            }
            meter.charge(spent, tally::Tally::default());
            self.outcome
                .solved
                .set(milp_core::space::shared::Shared::counters(&state).nodes());
            self.outcome.counted.set(state.domain().tally());

            let better = if job_stopped && self.spec.stop == ChildStop::Best {
                None
            } else {
                state
                    .value()
                    .filter(|value| cutoff.is_none_or(|cutoff| *value < cutoff))
                    .and_then(|_| state.incumbent())
                    .map(|kept| kept.solution().point().clone())
            };
            match (better, done) {
                (Some(point), _) => method::SubSolveOutcome::Found(point),
                (None, true) => method::SubSolveOutcome::Infeasible,
                (None, false) => method::SubSolveOutcome::Unsolved,
            }
        }
    }

    impl<A, K> method::SubSolve for Child<'_, A, K>
    where
        A: lowered::Lowered,
        K: state::Domain<Witness = A::Witness>,
    {
        fn solve(
            &self,
            child: &problem::MipProblem,
            budget: work::Units,
            meter: &mut work::Meter,
        ) -> method::SubSolveOutcome {
            tracing::dispatcher::with_default(
                &tracing::Dispatch::new(neighbourhood::Silent),
                || self.run(child, budget, meter),
            )
        }
    }

    struct ChildOutcome {
        solved: Cell<u64>,
        counted: Cell<tally::Tally>,
        failed: Cell<Option<invariant::Error>>,
    }

    impl Default for ChildOutcome {
        fn default() -> ChildOutcome {
            ChildOutcome {
                solved: Cell::new(0),
                counted: Cell::new(tally::Tally::default()),
                failed: Cell::new(None),
            }
        }
    }
}
pub mod run {
    //! Shared single-call neighbourhood child execution and post-member [`super::Polish`] implementation.

    use std::sync::Arc;
    use std::time::Instant;

    use milp_core::certificate::proof;
    use milp_core::control::{self, tally, work};
    use milp_core::invariant;
    use milp_core::model::{column, level, problem};
    use milp_core::space::method as core_method;
    use milp_core::space::{self, point, record};

    use crate::heur::{candidate, evaluator, neighbourhood as heur_neighbourhood};
    use crate::member::neighbourhood::{self, child, searched};
    use crate::member::{self, polish};
    use crate::portfolio::method;
    use crate::state;
    use crate::tree::{constants, lowered, propagate};

    /// Shared neighbourhood runner used by post-member polish, root RENS, and tree-node RINS.
    pub struct Run<'p, A: lowered::Lowered> {
        build: member::Build<'p, A>,
        settings: neighbourhood::Settings,
        presolve: milp_core::presolve::settings::Settings,
        constants: constants::Constants,
        aside: constants::Constants,
        grain: work::Units,
    }

    impl<'p, A: lowered::Lowered> Run<'p, A> {
        /// Creates a shared neighbourhood runner from its builder, settings, presolve config, normal
        /// and shadow search constants, and work grain.
        pub fn new(
            build: member::Build<'p, A>,
            settings: neighbourhood::Settings,
            presolve: milp_core::presolve::settings::Settings,
            constants: constants::Constants,
            aside: constants::Constants,
            grain: work::Units,
        ) -> Run<'p, A> {
            Run {
                build,
                settings,
                presolve,
                constants,
                aside,
                grain,
            }
        }

        pub(crate) fn settings(&self) -> neighbourhood::Settings {
            self.settings
        }

        pub(crate) fn grain(&self) -> work::Units {
            self.grain
        }

        pub(crate) fn form(
            &mut self,
        ) -> Result<Option<(Arc<problem::MipProblem>, A, u64)>, invariant::Error> {
            (self.build)()
        }

        pub(crate) fn search<K>(
            &mut self,
            state: &state::MipState<K>,
            request: SearchRequest<'_, A>,
        ) -> Result<searched::Searched<A::Witness>, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let inward = request.acceptor.exact_inward(request.kept.clone());
            let near = inward.as_ref().and_then(|point| {
                heur_neighbourhood::Neighbourhood::of(request.mip, point, request.reference)
            });
            let (Some(inward), Some(near)) = (inward, near) else {
                return Ok(searched::Searched::skipped("foreign", 0, 0));
            };
            let (integers, fixed) = (near.integers(), near.fixed().len());
            let child_mip = match near.reaches(self.settings.floor) {
                true => near.child(request.mip),
                false => None,
            };
            let Some(child_mip) = child_mip else {
                return Ok(searched::Searched::skipped("floor", integers, fixed));
            };

            self.run_child(
                state,
                ChildCall {
                    mip: request.mip,
                    acceptor: request.acceptor,
                    child_mip,
                    cutoff: Some(inward),
                    stop: child::ChildStop::Best,
                    integers,
                    fixed,
                    cap: request.cap,
                    mode: request.mode,
                },
            )
        }

        pub(crate) fn search_soft<K>(
            &mut self,
            state: &state::MipState<K>,
            request: SearchRequest<'_, A>,
        ) -> Result<searched::Searched<A::Witness>, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let inward = request.acceptor.exact_inward(request.kept.clone());
            let near = inward.as_ref().and_then(|point| {
                heur_neighbourhood::Neighbourhood::soft_of(
                    request.mip,
                    point,
                    request.reference,
                    self.settings.floor,
                )
            });
            let (Some(inward), Some(near)) = (inward, near) else {
                return Ok(searched::Searched::skipped("foreign", 0, 0));
            };
            let (integers, fixed) = (near.integers(), near.fixed().len());
            let child_mip = match near.reaches(self.settings.floor) {
                true => near.child(request.mip),
                false => None,
            };
            let Some(child_mip) = child_mip else {
                return Ok(searched::Searched::skipped("floor", integers, fixed));
            };

            self.run_child(
                state,
                ChildCall {
                    mip: request.mip,
                    acceptor: request.acceptor,
                    child_mip,
                    cutoff: Some(inward),
                    stop: child::ChildStop::Best,
                    integers,
                    fixed,
                    cap: request.cap,
                    mode: request.mode,
                },
            )
        }

        pub(crate) fn search_local_branching<K>(
            &mut self,
            state: &state::MipState<K>,
            request: LocalBranchingRequest<'_, A>,
        ) -> Result<searched::Searched<A::Witness>, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let Some(inward) = request.acceptor.exact_inward(request.kept.clone()) else {
                return Ok(searched::Searched::skipped("foreign", 0, 0));
            };
            let Some((child_mip, binaries)) =
                heur_neighbourhood::LocalBranching::child(request.mip, &inward, request.k)
            else {
                return Ok(searched::Searched::skipped("floor", 0, 0));
            };

            self.run_child(
                state,
                ChildCall {
                    mip: request.mip,
                    acceptor: request.acceptor,
                    child_mip,
                    cutoff: Some(inward),
                    stop: child::ChildStop::Best,
                    integers: binaries,
                    fixed: 0,
                    cap: request.cap,
                    mode: request.mode,
                },
            )
        }

        pub(crate) fn search_proximity<K>(
            &mut self,
            state: &state::MipState<K>,
            request: ProximityRequest<'_, A>,
        ) -> Result<searched::Searched<A::Witness>, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let Some(inward) = request.acceptor.exact_inward(request.kept.clone()) else {
                return Ok(searched::Searched::skipped("foreign", 0, 0));
            };
            let Some((child_mip, binaries)) = heur_neighbourhood::Proximity::child(
                request.mip,
                &inward,
                request.level,
                request.target_linear,
            ) else {
                return Ok(searched::Searched::skipped("floor", 0, 0));
            };

            self.run_child(
                state,
                ChildCall {
                    mip: request.mip,
                    acceptor: request.acceptor,
                    child_mip,
                    cutoff: None,
                    stop: child::ChildStop::FirstIncumbent,
                    integers: binaries,
                    fixed: 0,
                    cap: request.cap,
                    mode: request.mode,
                },
            )
        }

        pub(crate) fn search_rens<K>(
            &mut self,
            state: &state::MipState<K>,
            request: RensRequest<'_, A>,
        ) -> Result<searched::Searched<A::Witness>, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let Some(rens) = heur_neighbourhood::Rens::of_floor(
                request.mip,
                request.reference,
                self.settings.floor,
            ) else {
                return Ok(searched::Searched::skipped("foreign", 0, 0));
            };
            let (integers, fixed) = (rens.integers(), rens.fixed());
            let child_mip = match rens.reaches(self.settings.floor) {
                true => rens.child(request.mip),
                false => None,
            };
            let Some(child_mip) = child_mip else {
                return Ok(searched::Searched::skipped("floor", integers, fixed));
            };

            self.run_child(
                state,
                ChildCall {
                    mip: request.mip,
                    acceptor: request.acceptor,
                    child_mip,
                    cutoff: None,
                    stop: request.stop,
                    integers,
                    fixed,
                    cap: request.cap,
                    mode: request.mode,
                },
            )
        }

        fn run_child<K>(
            &mut self,
            state: &state::MipState<K>,
            call: ChildCall<'_, A>,
        ) -> Result<searched::Searched<A::Witness>, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let stall = self
                .settings
                .stall
                .allowance(call.integers, call.fixed, self.grain);
            let Some((_, domain, _)) = (self.build)()? else {
                return Ok(searched::Searched::skipped(
                    "unbuilt",
                    call.integers,
                    call.fixed,
                ));
            };
            let mut meter = work::Meter::default();
            let sub = child::Child::new(
                domain,
                child::ChildSpec {
                    parent: state.domain(),
                    level: milp_core::space::shared::Shared::level(state),
                    held: state.held().to_vec(),
                    cutoff: call.cutoff,
                    stop: call.stop,
                    running: method::Kind::Improvement,
                },
                child::ChildLimits {
                    nodes: self.settings.nodes,
                    presolve: self.presolve,
                    constants: match call.mode {
                        RunMode::Shadow => self.aside,
                        RunMode::Active => self.constants,
                    },
                    slice: self.grain,
                    stall,
                    job: state.job().map(|job| job.sub(job.frame().half())),
                },
            );
            let ended = core_method::SubSolve::solve(&sub, &call.child_mip, call.cap, &mut meter);
            let (nodes, counted, failed) = (sub.solved(), sub.counted(), sub.failed());
            drop(sub);
            let mut check = work::Meter::default();
            let checked = match &ended {
                core_method::SubSolveOutcome::Found(point) => evaluator::Evaluator
                    .evaluate(
                        candidate::Candidate::Integral(point.clone()),
                        call.mip,
                        &space::Identity,
                        call.acceptor,
                        None,
                        &mut check,
                    )
                    .ok()
                    .and_then(|found| found.outward(call.acceptor)),
                core_method::SubSolveOutcome::Infeasible
                | core_method::SubSolveOutcome::Unsolved => None,
            };
            let outcome = match (&ended, &checked) {
                (core_method::SubSolveOutcome::Found(_), Some(_)) => "found",
                (core_method::SubSolveOutcome::Found(_), None) => "refused",
                (core_method::SubSolveOutcome::Infeasible, _) => "none",
                (core_method::SubSolveOutcome::Unsolved, _) => "open",
            };
            let found = checked.and_then(|solution| {
                let worth = state.worth(solution.proof().witness())?;
                Some(searched::Found { solution, worth })
            });

            Ok(searched::Searched::new(
                outcome,
                searched::SearchMetrics {
                    integers: call.integers,
                    fixed: call.fixed,
                    spent: meter.spent().add(check.spent()),
                    counted: counted.add(meter.tally()).add(check.tally()),
                    nodes,
                },
                found,
                failed,
            ))
        }
    }

    impl<'p, A: lowered::Lowered> neighbourhood::Neighbourhood<'p, A> {
        fn shadow(&self) -> bool {
            self.run.settings().switch == neighbourhood::Switch::Shadow
        }

        fn left<K: state::Domain>(&mut self, state: &state::MipState<K>) -> u64 {
            let key = neighbourhood::HoldKey {
                level: milp_core::space::shared::Shared::level(state).id(),
                held: state.held().to_vec(),
            };
            if self.cursor.ran.as_ref() != Some(&key) {
                self.cursor.ran = Some(key);
                self.cursor.calls = 0;
            }

            self.run.settings().calls.saturating_sub(self.cursor.calls)
        }

        fn charge<K: state::Domain>(
            &self,
            state: &mut state::MipState<K>,
            counted: tally::Tally,
            units: work::Units,
        ) -> work::Units {
            milp_core::space::shared::Shared::count(state, counted);
            state.charge(units);

            units
        }
    }

    impl<'p, A, K> neighbourhood::Polish<K> for neighbourhood::Neighbourhood<'p, A>
    where
        A: lowered::Lowered,
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        fn polish(
            &mut self,
            state: &mut state::MipState<K>,
            steer: Option<&member::Steer>,
            opening: neighbourhood::Opening,
            beyond: work::Units,
        ) -> Result<polish::PassOutcome, invariant::Error> {
            let shadow = self.shadow();
            let net = match shadow {
                true => neighbourhood::Neighbourhood::<A>::aside(self.config.net),
                false => self.config.net,
            };
            if let Some(lent) = steer
                && self.run.settings().reference == neighbourhood::Reference::Earlier
            {
                self.cursor.carried = Some(lent.clone());
                self.cursor.ran_out = None;
            }
            let carried = match steer {
                Some(_) => neighbourhood::Reference::Level,
                None => neighbourhood::Reference::Earlier,
            };
            let steer = steer.cloned().or_else(|| self.cursor.carried.clone());
            let (Some(value), Some(steer)) = (state.value(), steer) else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            let level = milp_core::space::shared::Shared::level(state);
            let placed = match self.run.settings().levels {
                neighbourhood::Levels::Every => true,
                neighbourhood::Levels::Last => level.position() == level::Position::Last,
            };
            let starts = match self.run.settings().start {
                neighbourhood::Start::Inherited => opening.inherited == Some(value),
                neighbourhood::Start::Any => true,
            };
            if !placed || !starts || !milp_core::space::shared::Shared::open(state) || net.fired() {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let left = self.left(state);
            if left == 0 {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            if beyond.get() == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(work::Units::new(0)));
            }
            let cap = self.run.settings().cap(opening.spent, self.run.grain());
            if carried == neighbourhood::Reference::Earlier
                && self.run.settings().spent.leaves(self.cursor.ran_out, cap)
            {
                searched::Searched::<A::Witness>::skipped("spent", 0, 0).record(
                    level.id(),
                    shadow,
                    value,
                    cap,
                );
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let Some((mip, acceptor, read)) = self.run.form()? else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            let mut spent = match shadow {
                true => work::Units::new(0),
                false => {
                    let formed = self.config.weights.read(read);
                    self.charge(
                        state,
                        tally::Tally::read(read).add(tally::Tally::charged(formed)),
                        formed,
                    )
                }
            };
            let Some(mut kept) = state
                .incumbent()
                .map(|incumbent| incumbent.solution().point().clone())
            else {
                return Ok(polish::PassOutcome::Completed(spent));
            };
            let mut value = value;
            let (mut ran_out, mut lowered, mut last_outcome) =
                (None, ChildProgress::Unimproved, None);
            let mode = match shadow {
                true => RunMode::Shadow,
                false => RunMode::Active,
            };
            for _ in 0..left {
                if milp_core::space::shared::Shared::bound(state)
                    .is_some_and(|bound| bound >= proof::Proven::Bound(value))
                    || net.fired()
                {
                    break;
                }
                let remaining = beyond.less(spent);
                if remaining.get() == 0 {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                let effective_cap = cap.min(remaining);
                self.cursor.calls = self.cursor.calls.saturating_add(1);
                let took = Instant::now();
                let searched = self.run.search(
                    state,
                    SearchRequest {
                        mip: &mip,
                        acceptor: &acceptor,
                        reference: steer.point(),
                        kept: &kept,
                        cap: effective_cap,
                        mode,
                    },
                )?;
                last_outcome = Some(searched.outcome());
                let truncated = effective_cap < cap && searched.spent() >= effective_cap;
                ran_out = (effective_cap == cap
                    && searched.outcome() == "open"
                    && searched.spent() >= effective_cap)
                    .then_some(cap);
                let improved = self.finish_child(
                    state,
                    searched,
                    level.id(),
                    (mode, effective_cap, took),
                    (&mut spent, &mut kept, &mut value),
                )?;
                if truncated {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                if improved == ChildProgress::Unimproved {
                    break;
                }
                lowered = ChildProgress::Improved;
            }
            if carried == neighbourhood::Reference::Level {
                self.cursor.ran_out = ran_out.filter(|_| lowered == ChildProgress::Unimproved);
            }

            if lowered == ChildProgress::Unimproved
                && !shadow
                && milp_core::space::shared::Shared::open(state)
                && !net.fired()
            {
                let settings = self.run.settings();
                if settings.soft_rins == propagate::Switch::On && last_outcome == Some("floor") {
                    let remaining = beyond.less(spent);
                    if remaining.get() == 0 {
                        return Ok(polish::PassOutcome::ExhaustedPast(spent));
                    }
                    let planned_soft = work::Units::new(cap.get() / 2).max(self.run.grain());
                    let effective_soft = planned_soft.min(remaining);
                    let took = Instant::now();
                    let searched = self.run.search_soft(
                        state,
                        SearchRequest {
                            mip: &mip,
                            acceptor: &acceptor,
                            reference: steer.point(),
                            kept: &kept,
                            cap: effective_soft,
                            mode,
                        },
                    )?;
                    let truncated =
                        effective_soft < planned_soft && searched.spent() >= effective_soft;
                    lowered = self.finish_child(
                        state,
                        searched,
                        level.id(),
                        (mode, effective_soft, took),
                        (&mut spent, &mut kept, &mut value),
                    )?;
                    if truncated {
                        return Ok(polish::PassOutcome::ExhaustedPast(spent));
                    }
                }
                if lowered == ChildProgress::Unimproved
                    && settings.proximity == propagate::Switch::On
                    && let Some(target_linear) = proximity_target(&mip, state, level.id(), value)
                {
                    let remaining = beyond.less(spent);
                    if remaining.get() == 0 {
                        return Ok(polish::PassOutcome::ExhaustedPast(spent));
                    }
                    let planned_prox =
                        cap.min(work::Units::new(self.run.grain().get().saturating_mul(16)));
                    let effective_prox = planned_prox.min(remaining);
                    let took = Instant::now();
                    let searched = self.run.search_proximity(
                        state,
                        ProximityRequest {
                            mip: &mip,
                            acceptor: &acceptor,
                            kept: &kept,
                            level: level.id(),
                            target_linear,
                            cap: effective_prox,
                            mode,
                        },
                    )?;
                    let truncated =
                        effective_prox < planned_prox && searched.spent() >= effective_prox;
                    lowered = self.finish_child(
                        state,
                        searched,
                        level.id(),
                        (mode, effective_prox, took),
                        (&mut spent, &mut kept, &mut value),
                    )?;
                    if truncated {
                        return Ok(polish::PassOutcome::ExhaustedPast(spent));
                    }
                }
                if lowered == ChildProgress::Unimproved
                    && settings.local_branching == propagate::Switch::On
                {
                    let binaries = heur_neighbourhood::LocalBranching::binaries(&mip);
                    let k = usize::try_from(settings.radius.get())
                        .unwrap_or(20)
                        .min(binaries / 4)
                        .max(usize::try_from(neighbourhood::Radius::MIN).unwrap_or(4));
                    let planned_lb =
                        cap.min(work::Units::new(self.run.grain().get().saturating_mul(16)));
                    if binaries > k && planned_lb.get() > 0 {
                        let remaining = beyond.less(spent);
                        if remaining.get() == 0 {
                            return Ok(polish::PassOutcome::ExhaustedPast(spent));
                        }
                        let effective_lb = planned_lb.min(remaining);
                        let took = Instant::now();
                        let searched = self.run.search_local_branching(
                            state,
                            LocalBranchingRequest {
                                mip: &mip,
                                acceptor: &acceptor,
                                kept: &kept,
                                k,
                                cap: effective_lb,
                                mode,
                            },
                        )?;
                        let outcome = searched.outcome();
                        let truncated =
                            effective_lb < planned_lb && searched.spent() >= effective_lb;
                        lowered = self.finish_child(
                            state,
                            searched,
                            level.id(),
                            (mode, effective_lb, took),
                            (&mut spent, &mut kept, &mut value),
                        )?;
                        if truncated {
                            return Ok(polish::PassOutcome::ExhaustedPast(spent));
                        }
                        if lowered == ChildProgress::Unimproved
                            && outcome == "none"
                            && let Some(wide_k) = k.checked_mul(2).filter(|wide| *wide < binaries)
                        {
                            let remaining = beyond.less(spent);
                            if remaining.get() == 0 {
                                return Ok(polish::PassOutcome::ExhaustedPast(spent));
                            }
                            let effective_wide = planned_lb.min(remaining);
                            let took = Instant::now();
                            let searched = self.run.search_local_branching(
                                state,
                                LocalBranchingRequest {
                                    mip: &mip,
                                    acceptor: &acceptor,
                                    kept: &kept,
                                    k: wide_k,
                                    cap: effective_wide,
                                    mode,
                                },
                            )?;
                            let truncated =
                                effective_wide < planned_lb && searched.spent() >= effective_wide;
                            let _ = self.finish_child(
                                state,
                                searched,
                                level.id(),
                                (mode, effective_wide, took),
                                (&mut spent, &mut kept, &mut value),
                            )?;
                            if truncated {
                                return Ok(polish::PassOutcome::ExhaustedPast(spent));
                            }
                        }
                    }
                }
            }

            Ok(polish::PassOutcome::Completed(spent))
        }

        fn rescue_rens(
            &mut self,
            state: &mut state::MipState<K>,
            steer: Option<&member::Steer>,
            beyond: work::Units,
        ) -> Result<polish::PassOutcome, invariant::Error> {
            if self.shadow()
                || state.value().is_some()
                || !milp_core::space::shared::Shared::open(state)
                || self.config.net.fired()
                || self.run.settings().grains == 0
            {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let level = milp_core::space::shared::Shared::level(state);
            let placed = match self.run.settings().levels {
                neighbourhood::Levels::Every => true,
                neighbourhood::Levels::Last => level.position() == level::Position::Last,
            };
            let Some(steer) = steer.filter(|_| placed) else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            if self.left(state) == 0 {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            if beyond.get() == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(work::Units::new(0)));
            }
            let Some((mip, acceptor, read)) = self.run.form()? else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            self.cursor.calls = self.cursor.calls.saturating_add(1);
            let formed = self.config.weights.read(read);
            let mut spent = self.charge(
                state,
                tally::Tally::read(read).add(tally::Tally::charged(formed)),
                formed,
            );
            let remaining = beyond.less(spent);
            if remaining.get() == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(spent));
            }
            let grains = self.run.settings().grains.saturating_mul(4);
            let planned_cap = work::Units::new(self.run.grain().get().saturating_mul(grains));
            let effective_cap = planned_cap.min(remaining);
            let took = Instant::now();
            let searched = self.run.search_rens(
                state,
                RensRequest {
                    mip: &mip,
                    acceptor: &acceptor,
                    reference: steer.point(),
                    cap: effective_cap,
                    stop: child::ChildStop::Best,
                    mode: RunMode::Active,
                },
            )?;
            if let Some(error) = searched.failed() {
                return Err(error);
            }
            milp_core::space::record::Recorder::time(
                state.domain_mut(),
                record::Span::Action(took.elapsed()),
            );
            let truncated = effective_cap < planned_cap && searched.spent() >= effective_cap;
            spent = spent.add(
                self.charge(
                    state,
                    searched
                        .counted()
                        .counts()
                        .add(tally::Tally::improved(searched.spent())),
                    searched.spent(),
                ),
            );
            if let Some(found) = searched.into_found() {
                let span = tracing::debug_span!(
                    "heuristic",
                    point = control::Point::Heuristic.name(),
                    heuristic = "neighbourhood",
                );
                span.in_scope(|| {
                    state.advancing(method::Kind::Construction);
                    milp_core::space::shared::Shared::offer(state, found.solution);
                });
            }

            Ok(match truncated {
                true => polish::PassOutcome::ExhaustedPast(spent),
                false => polish::PassOutcome::Completed(spent),
            })
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum RunMode {
        Active,
        Shadow,
    }

    pub(crate) struct SearchRequest<'a, A> {
        pub(crate) mip: &'a problem::MipProblem,
        pub(crate) acceptor: &'a A,
        pub(crate) reference: &'a point::Relaxed,
        pub(crate) kept: &'a point::Point,
        pub(crate) cap: work::Units,
        pub(crate) mode: RunMode,
    }

    pub(crate) struct RensRequest<'a, A> {
        pub(crate) mip: &'a problem::MipProblem,
        pub(crate) acceptor: &'a A,
        pub(crate) reference: &'a point::Relaxed,
        pub(crate) cap: work::Units,
        pub(crate) stop: child::ChildStop,
        pub(crate) mode: RunMode,
    }

    struct ChildCall<'a, A> {
        mip: &'a problem::MipProblem,
        acceptor: &'a A,
        child_mip: problem::MipProblem,
        cutoff: Option<point::Point>,
        stop: child::ChildStop,
        integers: usize,
        fixed: usize,
        cap: work::Units,
        mode: RunMode,
    }

    pub(crate) struct LocalBranchingRequest<'a, A> {
        pub(crate) mip: &'a problem::MipProblem,
        pub(crate) acceptor: &'a A,
        pub(crate) kept: &'a point::Point,
        pub(crate) k: usize,
        pub(crate) cap: work::Units,
        pub(crate) mode: RunMode,
    }

    pub(crate) struct ProximityRequest<'a, A> {
        pub(crate) mip: &'a problem::MipProblem,
        pub(crate) acceptor: &'a A,
        pub(crate) kept: &'a point::Point,
        pub(crate) level: level::Id,
        pub(crate) target_linear: i128,
        pub(crate) cap: work::Units,
        pub(crate) mode: RunMode,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ChildProgress {
        Unimproved,
        Improved,
    }

    impl<'p, A: lowered::Lowered> neighbourhood::Neighbourhood<'p, A> {
        fn finish_child<K>(
            &self,
            state: &mut state::MipState<K>,
            searched: searched::Searched<A::Witness>,
            level_id: level::Id,
            (mode, cap, took): (RunMode, work::Units, Instant),
            (spent, kept, value): (
                &mut work::Units,
                &mut point::Point,
                &mut milp_core::model::value::Value,
            ),
        ) -> Result<ChildProgress, invariant::Error>
        where
            K: state::Domain<Method = method::Kind, Witness = A::Witness>,
        {
            let shadow = mode == RunMode::Shadow;
            searched.record(level_id, shadow, *value, cap);
            if let Some(error) = searched.failed() {
                if !shadow {
                    return Err(error);
                }
                tracing::warn!(
                    target: "crate::neighbourhood",
                    at = error.at(),
                    "neighbourhood failed"
                );
            }
            if !shadow {
                milp_core::space::record::Recorder::time(
                    state.domain_mut(),
                    record::Span::Action(took.elapsed()),
                );
                *spent = spent.add(
                    self.charge(
                        state,
                        searched
                            .counted()
                            .counts()
                            .add(tally::Tally::improved(searched.spent())),
                        searched.spent(),
                    ),
                );
            }
            let Some(found) = searched.into_found().filter(|found| found.worth < *value) else {
                return Ok(ChildProgress::Unimproved);
            };
            (*kept, *value) = (found.solution.point().clone(), found.worth);
            if !shadow {
                let span = tracing::debug_span!(
                    "heuristic",
                    point = control::Point::Heuristic.name(),
                    heuristic = "neighbourhood",
                );
                span.in_scope(|| {
                    state.advancing(method::Kind::Improvement);
                    milp_core::space::shared::Shared::offer(state, found.solution);
                });
            }

            Ok(ChildProgress::Improved)
        }
    }

    fn proximity_target<K: state::Domain>(
        mip: &problem::MipProblem,
        state: &state::MipState<K>,
        level_id: level::Id,
        value: milp_core::model::value::Value,
    ) -> Option<i128> {
        let listed = mip.objectives().level(level_id)?;
        let offset = listed.offset();
        let has_continuous = mip
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() == column::Integrality::Continuous);
        let cur_lin = if has_continuous {
            value.ceil().checked_sub(offset)?
        } else {
            value.integral()?.checked_sub(offset)?
        };
        let bnd_lin = match milp_core::space::shared::Shared::bound(state) {
            Some(proof::Proven::Bound(bnd)) => {
                let raw = if has_continuous {
                    bnd.floor()
                } else {
                    bnd.ceil()
                };
                raw.checked_sub(offset)?
            }
            _ => return None,
        };
        if cur_lin <= bnd_lin {
            return None;
        }
        let gap = cur_lin.saturating_sub(bnd_lin);
        let scale = cur_lin
            .saturating_abs()
            .max(bnd_lin.saturating_abs())
            .max(1);
        if gap > 4 && gap.saturating_mul(5) > scale {
            return None;
        }
        let step = if gap <= 4 { 1 } else { (gap / 4).max(1) };

        Some(cur_lin.saturating_sub(step))
    }
}
pub mod searched {
    //! Outcome record for one neighbourhood child sub-solve run.

    use milp_core::control::{tally, work};
    use milp_core::invariant;
    use milp_core::model::{level, value};
    use milp_core::space::solution;

    /// Accepted candidate solution returned by a neighbourhood child paired with its active-level value.
    pub struct Found<W> {
        /// Evaluator- and acceptor-verified solution.
        pub solution: solution::Solution<W>,
        /// Value at which the parent state ranks [`Found::solution`].
        pub worth: value::Value,
    }

    /// Fixing counts, work, tally, and node metrics from one neighbourhood child run.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SearchMetrics {
        /// Total integer columns inspected for agreement.
        pub integers: usize,
        /// Number of integer columns fixed by agreement.
        pub fixed: usize,
        /// Combined deterministic work spent by the child and parent re-check.
        pub spent: work::Units,
        /// Raw work tally pricing to [`SearchMetrics::spent`].
        pub counted: tally::Tally,
        /// Branch-and-bound nodes solved inside the child.
        pub nodes: u64,
    }

    /// Structured result of one neighbourhood child run.
    pub struct Searched<W> {
        outcome: &'static str,
        metrics: SearchMetrics,
        found: Option<Found<W>>,
        failed: Option<invariant::Error>,
    }

    impl<W> Searched<W> {
        /// Constructs a [`Searched`] result from its outcome label, metrics, optional found solution,
        /// and optional child invariant error.
        pub fn new(
            outcome: &'static str,
            metrics: SearchMetrics,
            found: Option<Found<W>>,
            failed: Option<invariant::Error>,
        ) -> Searched<W> {
            Searched {
                outcome,
                metrics,
                found,
                failed,
            }
        }

        /// Constructs a zero-work skipped result when no child sub-solve was launched.
        pub fn skipped(outcome: &'static str, integers: usize, fixed: usize) -> Searched<W> {
            Searched::new(
                outcome,
                SearchMetrics {
                    integers,
                    fixed,
                    spent: work::Units::new(0),
                    counted: tally::Tally::default(),
                    nodes: 0,
                },
                None,
                None,
            )
        }

        /// Returns the short outcome label (`foreign`, `floor`, `unbuilt`, `spent`, `found`, `refused`, `none`, `open`).
        pub fn outcome(&self) -> &'static str {
            self.outcome
        }

        /// Returns total integer columns inspected.
        pub fn integers(&self) -> usize {
            self.metrics.integers
        }

        /// Returns integer columns fixed by agreement.
        pub fn fixed(&self) -> usize {
            self.metrics.fixed
        }

        /// Returns total work spent by the child and parent re-check.
        pub fn spent(&self) -> work::Units {
            self.metrics.spent
        }

        /// Returns raw work counts pricing to [`Searched::spent`].
        pub fn counted(&self) -> tally::Tally {
            self.metrics.counted
        }

        /// Returns branch-and-bound nodes solved by the child.
        pub fn nodes(&self) -> u64 {
            self.metrics.nodes
        }

        /// Returns the ranked objective value of any accepted candidate.
        pub fn worth(&self) -> Option<value::Value> {
            self.found.as_ref().map(|found| found.worth)
        }

        /// Returns any invariant error encountered inside the child.
        pub fn failed(&self) -> Option<invariant::Error> {
            self.failed
        }

        /// Emits the structured `crate::neighbourhood` tracing event for this run.
        pub fn record(
            &self,
            level: level::Id,
            shadow: bool,
            value: value::Value,
            cap: work::Units,
        ) {
            tracing::info!(
                target: "crate::neighbourhood",
                level = level.get(),
                shadow,
                value = value.integral(),
                integers = self.metrics.integers,
                fixed = self.metrics.fixed,
                cap = cap.get(),
                work = self.metrics.spent.get(),
                nodes = self.metrics.nodes,
                worth = self.worth().and_then(value::Value::integral),
                outcome = self.outcome,
                "neighbourhood"
            );
        }

        /// Consumes this record and returns any accepted [`Found`] solution.
        pub fn into_found(self) -> Option<Found<W>> {
            self.found
        }
    }
}

use tracing::level_filters::LevelFilter;
use tracing::subscriber::Interest;
use tracing::{Event, Metadata, Subscriber, span};

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::invariant;
use milp_core::model::{level, ratio, value};
use milp_core::space::{change, hold, record};

use crate::member::{self, polish};
use crate::state;
use crate::tree::{constants, lowered};

/// Level-opening context passed to [`Polish::polish`].
#[derive(Clone, Copy, Debug)]
pub struct Opening {
    /// Incumbent value when the level opened, if any.
    pub inherited: Option<value::Value>,
    /// Deterministic work spent at the active level so far.
    pub spent: work::Units,
}

/// Object-safe seam invoked by a case after polish passes to run neighbourhood search.
pub trait Polish<K: state::Domain> {
    /// Runs neighbourhood search on `state`, returning deterministic work charged and truncation status.
    fn polish(
        &mut self,
        state: &mut state::MipState<K>,
        steer: Option<&member::Steer>,
        opening: Opening,
        beyond: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error>;

    /// Runs root LP RENS construction on unheld open levels when earlier rescue leaves no incumbent.
    fn rescue_rens(
        &mut self,
        state: &mut state::MipState<K>,
        steer: Option<&member::Steer>,
        beyond: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error> {
        let _ = (state, steer, beyond);

        Ok(polish::PassOutcome::Completed(work::Units::new(0)))
    }
}

/// At which levels the neighbourhood search runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Levels {
    /// Run at every level.
    Every,
    /// Run only at the final level where improvements do not shift earlier holds.
    Last,
}

/// Which relaxed steering point the neighbourhood fixes agreeing columns against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reference {
    /// Only a relaxed point lent at the currently active level.
    Level,
    /// Fall back to the last relaxed point lent at an earlier level when none was lent here.
    Earlier,
}

/// Whether the neighbourhood pass runs, runs in shadow mode for tracing only, or is disabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Disabled; nothing is built or run.
    Off,
    /// Run silently for tracing metrics without charging work or offering solutions.
    Shadow,
    /// Run normally, charging work and offering improving solutions.
    On,
}

/// Which incumbents qualify to start neighbourhood search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Start {
    /// Run only while the incumbent still has the value inherited when the level opened.
    Inherited,
    /// Run from any incumbent on an open level.
    Any,
}

/// Policy for skipping a carried reference after an earlier child exhausted its full cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Spent {
    /// Always search carried references.
    Off,
    /// Skip a carried reference when this child's cap is strictly smaller than the cap that ran out.
    Smaller,
}

impl Spent {
    /// Returns `true` when a carried reference whose prior child exhausted `ran_out` should be skipped at `cap`.
    pub fn leaves(&self, ran_out: Option<work::Units>, cap: work::Units) -> bool {
        match self {
            Spent::Off => false,
            Spent::Smaller => ran_out.is_some_and(|ran_out| cap < ran_out),
        }
    }
}

/// Early-stall cutoff for a neighbourhood child making no improvement over its cutoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stall {
    /// Never stall early; run until work cap, node cap, or tree exhaustion.
    Off,
    /// Stop after `grains` grains without improvement when fixed share is below `below` and at
    /// least `free` integer columns remain unfixed.
    After {
        /// Number of grains allowed without improvement.
        grains: u64,
        /// Strict upper threshold on fixed-integer share enabling stalling.
        below: ratio::Ratio,
        /// Minimum number of unfixed integer columns required to enable stalling.
        free: u64,
    },
}

impl Stall {
    /// Returns the stall work allowance for a child fixing `fixed` of `integers` columns, or `None`.
    pub fn allowance(
        &self,
        integers: usize,
        fixed: usize,
        grain: work::Units,
    ) -> Option<work::Units> {
        let Stall::After {
            grains,
            below,
            free,
        } = *self
        else {
            return None;
        };
        let left = u64::try_from(integers.saturating_sub(fixed)).unwrap_or(u64::MAX);
        let fixed = u128::try_from(fixed).unwrap_or(u128::MAX);
        let integers = u128::try_from(integers).unwrap_or(u128::MAX);
        let under = fixed.saturating_mul(u128::from(below.denominator().get()))
            < integers.saturating_mul(u128::from(below.numerator()));

        (under && left >= free).then(|| work::Units::new(grain.get().saturating_mul(grains)))
    }
}

/// Checked Hamming-ball radius `k >= Radius::MIN` for local branching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Radius(u32);

impl Radius {
    /// Minimum admissible local-branching radius (`4`).
    pub const MIN: u32 = 4;

    /// Default local-branching radius (`20`).
    pub const DEFAULT: Radius = Radius(20);

    /// Constructs a validated local-branching radius, returning `None` when `value < Radius::MIN`.
    pub const fn new(value: u32) -> Option<Radius> {
        match value >= Radius::MIN {
            true => Some(Radius(value)),
            false => None,
        }
    }

    /// Returns the validated integer radius.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for Radius {
    fn default() -> Radius {
        Radius::DEFAULT
    }
}

/// Configuration for the post-member [`Neighbourhood`] search pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Execution mode (`Off`, `Shadow`, or `On`).
    pub switch: Switch,
    /// Child work cap as a fraction of level work spent.
    pub part: ratio::Ratio,
    /// Upper bound on child work cap in multiples of `grain`.
    pub grains: u64,
    /// Maximum branch-and-bound nodes solved per child.
    pub nodes: u64,
    /// Minimum fraction of free integer columns that must agree to build a child.
    pub floor: ratio::Ratio,
    /// Maximum neighbourhood calls per `(level, holds)`.
    pub calls: u64,
    /// Reference-point source (`Level` or `Earlier`).
    pub reference: Reference,
    /// Eligible levels (`Every` or `Last`).
    pub levels: Levels,
    /// Eligible starting incumbents (`Inherited` or `Any`).
    pub start: Start,
    /// Early-stall rule for unimproved children.
    pub stall: Stall,
    /// Rule for skipping carried references that previously ran out of budget.
    pub spent: Spent,
    /// Allow soft RINS ranking fallback when strict agreement falls short of `floor`.
    pub soft_rins: crate::tree::propagate::Switch,
    /// Run a local-branching Hamming-ball child MIP when RINS fails to improve.
    pub local_branching: crate::tree::propagate::Switch,
    /// Run a proximity-search feasibility child MIP when RINS fails to improve on tight gaps.
    pub proximity: crate::tree::propagate::Switch,
    /// Hamming-ball radius `k` used for local branching.
    pub radius: Radius,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            switch: Switch::Off,
            part: ratio::Ratio::new(1, 8).unwrap_or(ratio::Ratio::ZERO),
            grains: 64,
            nodes: 256,
            floor: ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO),
            calls: 1,
            reference: Reference::Earlier,
            levels: Levels::Last,
            start: Start::Any,
            stall: Stall::Off,
            spent: Spent::Off,
            soft_rins: crate::tree::propagate::Switch::Off,
            local_branching: crate::tree::propagate::Switch::Off,
            proximity: crate::tree::propagate::Switch::Off,
            radius: Radius::DEFAULT,
        }
    }
}

impl Settings {
    /// Returns `true` when neighbourhood search is active (`On` or `Shadow`).
    pub fn runs(&self) -> bool {
        self.switch != Switch::Off
    }

    /// Computes the child's work cap from level work `opened` clamped to `[grain, grains * grain]`.
    pub fn cap(&self, opened: work::Units, grain: work::Units) -> work::Units {
        let most = work::Units::new(grain.get().saturating_mul(self.grains));
        let part = opened.portion(
            u64::from(self.part.numerator()),
            u64::from(self.part.denominator().get()),
        );

        part.max(grain).min(most.max(grain))
    }
}

/// Post-member relaxation-induced neighbourhood search pass over a case's incumbent.
pub struct Neighbourhood<'p, A: lowered::Lowered> {
    pub(crate) run: run::Run<'p, A>,
    pub(crate) config: NeighbourhoodConfig,
    pub(crate) cursor: NeighbourhoodCursor,
}

impl<'p, A: lowered::Lowered> Neighbourhood<'p, A> {
    /// Creates a neighbourhood pass from its problem builder, settings, pricing weights, grain,
    /// child presolve settings, normal search constants, and shadow-mode search constants.
    pub fn new(
        build: member::Build<'p, A>,
        settings: Settings,
        weights: work::Weights,
        grain: work::Units,
        presolve: milp_core::presolve::settings::Settings,
        constants: constants::Constants,
        aside: constants::Constants,
    ) -> Neighbourhood<'p, A> {
        Neighbourhood {
            run: run::Run::new(build, settings, presolve, constants, aside, grain),
            config: NeighbourhoodConfig {
                weights,
                net: constants.net(),
            },
            cursor: NeighbourhoodCursor::default(),
        }
    }

    /// Returns a shadow-safe safety net that strips countdown checks so shadow runs cannot shift
    /// when the parent solve's safety net fires.
    pub fn aside(net: net::SafetyNet) -> net::SafetyNet {
        match net {
            net::SafetyNet::Checks(_) => net::SafetyNet::Off,
            net::SafetyNet::Off | net::SafetyNet::Until(_) => net,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NeighbourhoodConfig {
    pub(crate) weights: work::Weights,
    pub(crate) net: net::SafetyNet,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HoldKey {
    pub(crate) level: level::Id,
    pub(crate) held: Vec<hold::Hold>,
}

#[derive(Default)]
pub(crate) struct NeighbourhoodCursor {
    pub(crate) carried: Option<member::Steer>,
    pub(crate) ran_out: Option<work::Units>,
    pub(crate) ran: Option<HoldKey>,
    pub(crate) calls: u64,
}

// Isolated child domain delegating rank/value queries to the parent while keeping raw counts and
// node totals local.
pub(crate) struct Board<'a, K> {
    parent: &'a K,
    counters: record::Counters,
    tally: tally::Tally,
}

impl<'a, K> Board<'a, K> {
    pub(crate) fn new(parent: &'a K) -> Board<'a, K> {
        Board {
            parent,
            counters: record::Counters::default(),
            tally: tally::Tally::default(),
        }
    }

    pub(crate) fn tally(&self) -> tally::Tally {
        self.tally
    }
}

impl<K> record::Recorder for Board<'_, K> {
    fn count(&mut self, tally: tally::Tally) {
        self.tally = self.tally.add(tally);
    }

    fn time(&mut self, _: record::Span) {}

    fn event(&mut self, event: record::Event) {
        if let record::Event::Node { pivots, warmth, .. } = event {
            self.counters = self.counters.node(pivots, warmth);
        }
    }
}

impl<K: state::Domain> state::Domain for Board<'_, K> {
    type Witness = K::Witness;
    type Rank = K::Rank;
    type Method = K::Method;

    fn rank(&self, witness: &K::Witness, level: level::Id) -> Option<K::Rank> {
        self.parent.rank(witness, level)
    }

    fn value(&self, rank: &K::Rank) -> value::Value {
        self.parent.value(rank)
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn switched(&mut self, _: level::View) {}

    fn found(&mut self, _: K::Method, _: level::Id, _: value::Value) {}

    fn proved(&mut self, _: level::Id, _: proof::Proven) {}

    fn fixed(&mut self, _: level::Id, _: change::Change) {}
}

// Tracing subscriber that suppresses child spans and events so parent traces remain clean.
pub(crate) struct Silent;

impl Subscriber for Silent {
    fn register_callsite(&self, _: &'static Metadata<'static>) -> Interest {
        Interest::sometimes()
    }

    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(LevelFilter::OFF)
    }

    fn enabled(&self, _: &Metadata<'_>) -> bool {
        false
    }

    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

    fn event(&self, _: &Event<'_>) {}

    fn enter(&self, _: &span::Id) {}

    fn exit(&self, _: &span::Id) {}
}

#[cfg(test)]
mod tests {
    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::member::neighbourhood;

    fn after(grains: u64, numerator: u32, denominator: u32, free: u64) -> neighbourhood::Stall {
        neighbourhood::Stall::After {
            grains,
            below: ratio::Ratio::new(numerator, denominator).unwrap_or(ratio::Ratio::ZERO),
            free,
        }
    }

    #[test]
    fn off_never_leaves_a_carried_reference() {
        assert!(
            !neighbourhood::Spent::Off.leaves(Some(work::Units::new(100)), work::Units::new(1))
        );
    }

    #[test]
    fn a_child_given_less_than_the_one_that_ran_out_is_left_alone() {
        assert!(
            neighbourhood::Spent::Smaller.leaves(Some(work::Units::new(100)), work::Units::new(99))
        );
    }

    #[test]
    fn a_child_given_as_much_or_more_runs() {
        assert!(
            !neighbourhood::Spent::Smaller
                .leaves(Some(work::Units::new(100)), work::Units::new(100))
        );
        assert!(
            !neighbourhood::Spent::Smaller
                .leaves(Some(work::Units::new(100)), work::Units::new(101))
        );
    }

    #[test]
    fn a_reference_whose_own_child_did_not_spend_its_cap_is_always_read() {
        assert!(!neighbourhood::Spent::Smaller.leaves(None, work::Units::new(1)));
    }

    #[test]
    fn off_never_stops_a_child() {
        assert_eq!(
            neighbourhood::Stall::Off.allowance(100, 10, work::Units::new(8)),
            None
        );
    }

    #[test]
    fn a_child_fixing_less_than_the_share_stops_after_its_grains() {
        let stall = after(4, 9, 10, 0);
        assert_eq!(
            stall.allowance(100, 89, work::Units::new(8)),
            Some(work::Units::new(32))
        );
    }

    #[test]
    fn a_child_fixing_the_share_or_more_runs_on() {
        let stall = after(4, 9, 10, 0);
        assert_eq!(stall.allowance(100, 90, work::Units::new(8)), None);
        assert_eq!(stall.allowance(100, 100, work::Units::new(8)), None);
    }

    #[test]
    fn the_whole_share_reaches_every_child_that_leaves_a_column_free() {
        let stall = after(2, 1, 1, 0);
        assert_eq!(
            stall.allowance(100, 99, work::Units::new(8)),
            Some(work::Units::new(16))
        );
        assert_eq!(stall.allowance(100, 100, work::Units::new(8)), None);
    }

    #[test]
    fn a_child_leaving_fewer_than_the_free_count_runs_on() {
        let stall = after(4, 9, 10, 12);
        assert_eq!(stall.allowance(100, 89, work::Units::new(8)), None);
        assert_eq!(
            stall.allowance(100, 88, work::Units::new(8)),
            Some(work::Units::new(32))
        );
    }
}
